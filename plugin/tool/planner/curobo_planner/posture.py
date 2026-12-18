"""Optional start-posture cost through cuRobo 0.9's cost-manager extension."""
from pathlib import Path

import curobo
from curobo.config_io import load_yaml
from curobo._src.rollout.cost_manager.cost_manager_robot import RobotCostManager
from curobo._src.rollout.cost_manager.cost_manager_robot_cfg import RobotCostManagerCfg


class PostureCostManager(RobotCostManager):
    def compute_costs(self, state, cost_collection=None, goal=None, **kwargs):
        costs = super().compute_costs(state, cost_collection, goal, **kwargs)
        cost = self.get_cost("start_cspace_dist")
        # Native 0.9 evaluates this term only in compute_convergence().
        if cost is not None and cost.enabled and goal is not None and goal.current_js is not None:
            # Optimizer aggregation requires [batch, horizon, cost_components].
            costs.add(cost.forward(state.joint_state.position, goal.current_js.position,
                                   goal.idxs_current_js.view(-1)).unsqueeze(-1), "start_cspace_dist")
        return costs


class PostureCostManagerCfg(RobotCostManagerCfg):
    def __post_init__(self):
        self.class_type = PostureCostManager

    @classmethod
    def create(cls, data_dict, **kwargs):
        return cls(**vars(RobotCostManagerCfg.create(data_dict, **kwargs)))


def posture_options(weights):
    """Keep native optimizer defaults; add an asset-owned posture objective."""
    root = Path(curobo.__file__).parent / "content/configs/task"
    options = {"cost_manager_config_instance_type": PostureCostManagerCfg}
    for solver, filename in (("ik", "ik/lbfgs_ik.yml"),
                             ("trajopt", "trajopt/lbfgs_bspline_trajopt.yml")):
        config = load_yaml(str(root / filename))
        config["rollout"]["cost_cfg"]["start_cspace_dist_cfg"] = {
            "weight": float(weights[f"{solver}_weight"]),
            "use_null_space": True,
            "only_terminal_cost": False,
        }
        options[f"{solver}_optimizer_configs"] = [config]
    return options
