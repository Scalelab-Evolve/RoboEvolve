"""Send only explicitly selected observation fields to the policy."""

from collections.abc import Mapping

import torch


class PolicyObservation:
    def __init__(self, fields):
        if not isinstance(fields, Mapping) or not fields:
            raise ValueError("policy_observation requires an explicit nonempty output-path mapping")
        self.fields = {}
        for path, spec in fields.items():
            parts = path.split("/")
            if parts[0] not in ("state", "vision") or len(parts) < 2 or any(not p for p in parts):
                raise ValueError("Policy output paths must be under state/ or vision/")
            spec = {"key": spec} if isinstance(spec, str) else dict(spec)
            if set(spec) - {"key", "indices", "pose"} or not isinstance(spec.get("key"), str):
                raise ValueError("Policy fields accept key, indices and pose only")
            if any(c in spec["key"] for c in "*?["):
                raise ValueError("Policy observation requires exact keys, not globs")
            self.fields[path] = spec
        paths = tuple(self.fields)
        if any(a != b and b.startswith(a + "/") for a in paths for b in paths):
            raise ValueError("Policy output paths overlap")

    def encode(self, observation, envs, instruction):
        if isinstance(instruction, str):
            prompts = [instruction] * len(envs)
        elif isinstance(instruction, Mapping):
            prompts = [instruction[env] for env in envs]
            if not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts):
                raise ValueError("Each selected environment needs a nonempty instruction")
        else:
            raise TypeError("instruction must be a string or a mapping from env IDs to strings")
        # Read each source once, even when several policy fields share a tensor.
        values = observation.read_many(tuple(dict.fromkeys(s["key"] for s in self.fields.values())), env_ids=envs)
        rows = [{"instruction": prompt, "env_idx": env} for env, prompt in zip(envs, prompts, strict=True)]
        for path, spec in self.fields.items():
            value = values[spec["key"]]
            if not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] != len(envs):
                raise ValueError("Policy fields must be env-first Tensor values")
            if "indices" in spec:
                value = value.index_select(
                    -1, torch.tensor(spec["indices"], device=value.device, dtype=torch.long)
                )
            if spec.get("pose", False):
                if value.shape != (len(envs), 7):
                    raise ValueError("Policy pose fields must be [N,7]")
                value = value[:, [0, 1, 2, 6, 3, 4, 5]]  # xyzw -> wxyz
            wire = value.detach().cpu().numpy()
            parts = path.split("/")
            for row, item in zip(rows, wire, strict=True):
                node = row
                for part in parts[:-1]:
                    node = node.setdefault(part, {})
                node[parts[-1]] = item
        return rows
