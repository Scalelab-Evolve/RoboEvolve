"""Planner-specific compatibility, candidate packing and result splitting."""
from collections.abc import Mapping, Sequence
import json

import torch

from plugin.common.batch import selected_env_ids
from roboevolve.plugin.plugin_manager import PackedBatch
from plugin.tool.planner.common.results import BatchPlanResult
from roboevolve.utils.pose import Pose


class PlannerBatchAdapter:
    @staticmethod
    def _rows(request):
        args = request.arguments
        selected = selected_env_ids(args)
        envs = args.get('envs', selected)
        if (not isinstance(envs, tuple) or not envs
                or any(type(env) is not int or env not in selected for env in envs)
                or set(envs) != set(selected)):
            raise ValueError('Planner candidate envs must cover the complete selected batch')
        qpos = args['start_pose'] if 'start_pose' in args else args['qpos']
        if (not isinstance(qpos, torch.Tensor) or qpos.ndim != 2
                or qpos.shape[0] != len(envs) or not torch.is_floating_point(qpos)):
            raise ValueError('Planner qpos requires a floating Tensor [rows,joints] aligned with envs')
        if 'target_joints' in args:
            target = args['target_joints']
            if any(k in args for k in ('target_pose', 'target_frame', 'target_path', 'start_pose')):
                raise ValueError('Cannot combine joint and pose targets')
            if (not isinstance(target, torch.Tensor) or target.ndim != 2 or target.shape[0] != len(envs)
                    or target.dtype != qpos.dtype or target.device != qpos.device):
                raise ValueError('Planner target_joints must align with qpos rows/dtype/device')
            return envs, qpos, tuple(target), ('target_joints', target.shape[1])
        target = args['target_pose'] if 'start_pose' in args else args['target_frame']
        if isinstance(target, Pose):
            target = target[:]
        if isinstance(target, torch.Tensor):
            if target.shape != (len(envs), 7):
                raise ValueError('Planner target_frame requires Tensor [rows,7]')
            target = tuple(Pose(row) for row in target)
        if not isinstance(target, Sequence) or len(target) != len(envs):
            raise ValueError('Planner target_frame must contain one target per row')
        # Inspect the actual tensor signatures rather than letting torch.cat or
        # backend conversion silently promote incompatible signals.
        signatures = []
        for row in target:
            frames = row if isinstance(row, Mapping) else {'': row}
            signature = []
            for name, value in frames.items():
                tensor = value[:] if isinstance(value, Pose) else value
                if not isinstance(tensor, torch.Tensor) or tensor.shape not in ((7,), (1, 7)):
                    raise ValueError('Planner targets must be Pose/Tensor rows of seven values')
                if tensor.dtype != qpos.dtype or tensor.device != qpos.device:
                    raise ValueError('Planner target dtype/device must match qpos')
                signature.append((name, tensor.dtype, tensor.device))
            signatures.append(frozenset(signature))
        path = args.get('target_path')
        if path is not None:
            paths = path if isinstance(path, Mapping) else {'': path}
            for tensor in paths.values():
                if (not isinstance(tensor, torch.Tensor) or tensor.ndim < 2
                        or tensor.shape[0] != len(envs) or tensor.dtype != qpos.dtype or tensor.device != qpos.device):
                    raise ValueError('Planner target_path must align with qpos rows/dtype/device')
        return envs, qpos, tuple(target), frozenset(signatures)

    def compatibility_key(self, request):
        args = request.arguments
        _, qpos, _, targets = self._rows(request)
        options = {k: v for k, v in args.items()
                   if k not in ('qpos', 'target_frame', 'target_joints', 'start_pose', 'target_pose', 'envs', 'env_ids', 'target_path')}
        try:
            options = json.dumps(options, sort_keys=True)
        except (TypeError, ValueError):
            return None  # Unknown options are valid only as singleton requests.
        path = args.get('target_path')
        paths = path if isinstance(path, Mapping) else {'': path}
        return (options, qpos.dtype, qpos.device, qpos.shape[1:], targets,
                None if path is None else frozenset((name, value.shape[1:], value.dtype, value.device)
                                                    for name, value in paths.items()))

    def pack(self, requests):
        first = requests[0]
        rows, envs, selected, targets, lengths = [], [], [], [], []
        for request in requests:
            row_envs, qpos, row_targets, _ = self._rows(request)
            rows.append(qpos)
            lengths.append(len(row_envs))
            envs.extend(row_envs)
            selected.extend(request.arguments['env_ids'])
            targets.extend(row_targets)
        navigation = 'start_pose' in first.arguments
        args = {**first.arguments, ('start_pose' if navigation else 'qpos'): torch.cat(rows, dim=0),
                'envs': tuple(envs), 'env_ids': tuple(dict.fromkeys(selected))}
        if 'target_joints' in first.arguments:
            args['target_joints'] = torch.stack(targets)
        elif navigation:
            args['target_pose'] = torch.cat([t[:] if isinstance(t, Pose) else t.reshape(1, 7) for t in targets])
        else:
            args['target_frame'] = tuple(targets)
        if first.arguments.get('target_path') is not None:
            path = first.arguments['target_path']
            args['target_path'] = ({name: torch.cat([r.arguments['target_path'][name] for r in requests], dim=0)
                                    for name in path} if isinstance(path, Mapping) else
                                   torch.cat([r.arguments['target_path'] for r in requests], dim=0))
        # Candidate envs may repeat. Lengths count computation rows, not envs.
        return PackedBatch(first.observation, args, tuple(lengths))

    def unpack(self, result, batch):
        lengths = batch.layout
        if not isinstance(result, BatchPlanResult) or len(result.results) != sum(lengths):
            raise TypeError('Planner must return one result per submitted row')
        outputs, offset = [], 0
        for size in lengths:
            outputs.append(BatchPlanResult(result.results[offset:offset + size]))
            offset += size
        return tuple(outputs)
