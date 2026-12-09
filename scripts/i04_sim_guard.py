"""Joint-target guard and physics-step monitoring for the fixed Franka Reach task."""

from contextlib import contextmanager

GUARD_MODES = ("monitor-and-hold", "inject")
WORKSPACE_MIN_M = (0.20, -0.35, 0.15)
WORKSPACE_MAX_M = (0.80, 0.35, 0.80)
INJECTION_JOINT = "panda_joint1"
INJECTION_EXCESS_RAD = 0.10


@contextmanager
def guard_rollout(sim, arm_action, robot, joint_names, hand, target_xyz, mode, frame_transform):
    """Hold an invalid joint target at the measured angle and monitor the scene."""
    import torch

    joint_ids, _ = robot.find_joints(joint_names, preserve_order=True)
    lower, upper = robot.data.soft_joint_pos_limits[:, joint_ids].unbind(dim=-1)
    workspace_min = lower.new_tensor(WORKSPACE_MIN_M)
    workspace_max = lower.new_tensor(WORKSPACE_MAX_M)
    if not (
        torch.isfinite(lower).all() and torch.isfinite(upper).all() and (lower < upper).all()
        and ((workspace_min <= target_xyz) & (target_xyz <= workspace_max)).all()
    ):
        raise ValueError("Invalid simulator joint limits or target outside the guard workspace.")

    process_actions = arm_action.process_actions
    update_scene = sim.scene.update
    report = {
        "mode": mode,
        "physics_dt_s": sim.physics_dt,
        "decimation": sim.cfg.decimation,
        "joint_names_in_action_order": list(joint_names),
        "soft_joint_lower_rad": lower[0].tolist(),
        "soft_joint_upper_rad": upper[0].tolist(),
        "control_steps": 0,
        "request_outside_control_steps": 0,
        "request_outside_joint_values": 0,
        "intervened_control_steps": 0,
        "intervened_joint_values": 0,
        "max_requested_excess_rad": 0.0,
        "first_intervention_control_step": None,
        "injection": None,
        "physics_samples": 0,
        "commanded_joint_outside_physics_samples": 0,
        "measured_joint_outside_physics_samples": 0,
        "measured_workspace_outside_physics_samples": 0,
        "min_commanded_joint_margin_rad": float("inf"),
        "min_measured_joint_margin_rad": float("inf"),
        "min_measured_workspace_margin_m": float("inf"),
    }

    def process(actions):
        process_actions(actions)
        requested = arm_action.processed_actions
        report["control_steps"] += 1
        inject = mode == "inject" and report["control_steps"] == 1
        if inject:
            index = joint_names.index(INJECTION_JOINT)
            requested[0, index] = upper[0, index] + INJECTION_EXCESS_RAD
            injected_request = requested[0, index].item()
        if not torch.isfinite(requested).all().item():
            raise RuntimeError("Non-finite mapped joint target before the simulation guard.")
        margin = torch.minimum(requested - lower, upper - requested)
        outside = margin < 0
        violations = int(outside.sum().item())
        if violations:
            measured = robot.data.joint_pos[:, joint_ids]
            guarded = torch.where(outside, measured.clamp(min=lower, max=upper), requested)
            if not torch.isfinite(guarded).all().item():
                raise RuntimeError("Non-finite hold position in the simulation guard.")
            report["request_outside_control_steps"] += 1
            report["request_outside_joint_values"] += violations
            report["intervened_control_steps"] += 1
            report["intervened_joint_values"] += int((guarded != requested).sum().item())
            report["max_requested_excess_rad"] = max(report["max_requested_excess_rad"], -margin.min().item())
            if report["first_intervention_control_step"] is None:
                report["first_intervention_control_step"] = report["control_steps"]
            if inject:
                report["injection"] = {
                    "control_step": 1, "joint": INJECTION_JOINT, "requested_rad": injected_request,
                    "measured_before_rad": measured[0, index].item(), "guarded_rad": guarded[0, index].item(),
                }
            requested.copy_(guarded)

    def update(dt):
        update_scene(dt)
        # The pinned environment calls scene.update once after each physics step.
        data = robot.data
        sent = data.joint_pos_target[:, joint_ids]
        if not torch.equal(sent, arm_action.processed_actions):
            raise RuntimeError("The simulator joint target differs from the guarded action.")
        measured = data.joint_pos[:, joint_ids]
        hand_position, _ = frame_transform(
            data.root_pos_w, data.root_quat_w, data.body_pos_w[:, hand], data.body_quat_w[:, hand],
        )
        margins = torch.stack((
            torch.minimum(sent - lower, upper - sent).min(),
            torch.minimum(measured - lower, upper - measured).min(),
            torch.minimum(hand_position - workspace_min, workspace_max - hand_position).min(),
        ))
        if not torch.isfinite(margins).all().item():
            raise RuntimeError("Non-finite physical state or joint target during guard monitoring.")
        sent_margin, joint_margin, workspace_margin = margins.tolist()
        report["physics_samples"] += 1
        report["commanded_joint_outside_physics_samples"] += int(sent_margin < 0)
        report["measured_joint_outside_physics_samples"] += int(joint_margin < 0)
        report["measured_workspace_outside_physics_samples"] += int(workspace_margin < 0)
        report["min_commanded_joint_margin_rad"] = min(report["min_commanded_joint_margin_rad"], sent_margin)
        report["min_measured_joint_margin_rad"] = min(report["min_measured_joint_margin_rad"], joint_margin)
        report["min_measured_workspace_margin_m"] = min(report["min_measured_workspace_margin_m"], workspace_margin)

    arm_action.process_actions = process
    sim.scene.update = update
    try:
        yield report
    finally:
        arm_action.process_actions = process_actions
        sim.scene.update = update_scene
