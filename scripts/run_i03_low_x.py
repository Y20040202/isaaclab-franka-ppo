"""Train and evaluate the low-X sampling candidate against the matched 2048-env baseline."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import yaml

from evaluate_i03_pair import evaluate as evaluate_policy
from evaluate_i03_parallel import changes, parallel_checkpoint, score, validated_summary
from run_i03_budget_probe import DESIGN as BENCHMARK_DESIGN, SEEDS
from run_i03_pilot import FINE_POSITION_TERM, LAB, ROOT, sha256, train_group, write_json, yaml_node

EVIDENCE = ROOT / "evidence/i03"
DESIGN = ROOT / "configs/i03-low-x-v1.json"
SAMPLER = ROOT / "scripts/i03_low_x_command.py"
COMMAND_CLASS = "i03_low_x_command:MixedXUniformPoseCommand"
BASELINE_CLASS = "isaaclab.envs.mdp.commands.pose_command:UniformPoseCommand"
SAMPLE_PREFIX = "I03 low-X sample: "
MANIFEST = "low-x-study.json"


def confirm_config(control, candidate, smoke):
    baseline_env = yaml.compose((control / "env.yaml").read_text())
    candidate_env = yaml.compose((candidate / "env.yaml").read_text())
    baseline_class = yaml_node(baseline_env, "commands", "ee_pose", "class_type")
    candidate_class = yaml_node(candidate_env, "commands", "ee_pose", "class_type")
    if (baseline_class.value, candidate_class.value) != (BASELINE_CLASS, COMMAND_CLASS):
        raise ValueError(f"Unexpected training command classes. See {candidate / 'env.yaml'}")
    candidate_class.value = baseline_class.value
    for tree in (baseline_env, candidate_env):
        tree.value = [(key, value) for key, value in tree.value if key.value != "log_dir"]
    baseline_agent = yaml.compose((control / "agent.yaml").read_text())
    candidate_agent = yaml.compose((candidate / "agent.yaml").read_text())
    if smoke:
        yaml_node(candidate_env, "scene", "num_envs").value = yaml_node(baseline_env, "scene", "num_envs").value
        yaml_node(candidate_agent, "max_iterations").value = yaml_node(baseline_agent, "max_iterations").value
    if yaml.serialize(baseline_env) != yaml.serialize(candidate_env):
        raise ValueError(f"Training environment differs beyond the X sampler. Compare {control} and {candidate}")
    if yaml.serialize(baseline_agent) != yaml.serialize(candidate_agent):
        raise ValueError(f"The PPO agent configuration differs. Compare {control} and {candidate}")


def check_sample(log, design):
    with log.open() as stream:
        sample = next((json.loads(line.split(SAMPLE_PREFIX, 1)[1]) for line in stream if SAMPLE_PREFIX in line), None)
    lower, upper = design["original_x_range_m"]
    if sample is None or not (
        lower - 1e-6 <= sample["min_x_m"] <= sample["max_x_m"] <= upper + 1e-6
        and 0 <= sample["extra_branch"] <= sample["in_extra_range"] <= sample["commands"]
    ):
        raise ValueError(f"Missing or inconsistent runtime sampler output in {log}")
    return sample


def region_report(case_ids, before, after):
    return {
        "evaluated": len(case_ids),
        "reached": [len(set(case_ids) & set(group["reached_cases"])) for group in (before, after)],
        "held_at_end": [len(set(case_ids) & set(group["held_at_end_cases"])) for group in (before, after)],
        "reached_changes": changes(case_ids, before["reached_cases"], after["reached_cases"]),
        "held_at_end_changes": changes(case_ids, before["held_at_end_cases"], after["held_at_end_cases"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=SEEDS, help="Train and evaluate one matched seed.")
    mode.add_argument("--evaluate-run", type=Path, help="Evaluate an existing full-budget run.")
    parser.add_argument("--smoke", action="store_true", help="Train for two iterations with 32 environments and verify the sampler.")
    args = parser.parse_args()
    if args.smoke and args.seed is None:
        parser.error("--smoke requires --seed.")

    run = args.evaluate_run.resolve(strict=True) if args.evaluate_run else None
    saved = json.loads((run / MANIFEST).read_text()) if run else None
    if saved and saved["smoke"]:
        parser.error("Evaluate a full-budget run. The smoke run only validates the training connection.")
    seed = saved["seed"] if saved else args.seed

    design = json.loads(DESIGN.read_text())
    benchmark = json.loads(BENCHMARK_DESIGN.read_text())
    archived = json.loads((EVIDENCE / "parallel-2048-benchmark.json").read_text())
    suite = ROOT / benchmark["holdout_suite"]
    suite_sha = sha256(suite)
    if suite_sha != benchmark["holdout_sha256"] or suite_sha != archived["suite_sha256"]:
        raise ValueError("Target suite differs from the frozen I03 benchmark.")
    goals = json.loads(suite.read_text())["goals"]
    case_ids = [goal["case_id"] for goal in goals]
    low, high = design["extra_x_range_m"]
    low_x_ids = [goal["case_id"] for goal in goals if low <= goal["target_pos_base_m"][0] <= high]
    if len(set(case_ids)) != 30 or len(case_ids) != 30 or len(low_x_ids) != 12:
        raise ValueError("Expected 30 unique benchmark cases with 12 low-X cases.")

    reference = next(result for result in archived["results"] if result["seed"] == seed)
    reference_dir = (ROOT / reference["source_summary"]).parent
    reference_sha = reference["checkpoint_sha256"]["parallel"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    provenance = {
        "seed": seed,
        "reference_sha256": reference_sha,
        "isaaclab_revision": revision,
        "suite_sha256": suite_sha,
        "design_sha256": sha256(DESIGN),
        "sampler_sha256": sha256(SAMPLER),
    }
    if saved:
        if any(saved[key] != value for key, value in provenance.items()):
            raise ValueError("Saved run provenance differs from the current study setup.")
        checkpoint = ROOT / saved["checkpoint"]
        if sha256(checkpoint) != saved["checkpoint_sha256"]:
            raise ValueError("Candidate checkpoint hash differs from the saved training run.")

    parent, _, actual_sha = parallel_checkpoint(seed, revision, reference["checkpoint_sha256"]["baseline"])
    if actual_sha != reference_sha:
        raise ValueError("Reference checkpoint differs from the benchmark policy.")
    control = parent / "A"
    config = json.loads((parent / "training-config.json").read_text())
    baseline_env = yaml.compose((control / "env.yaml").read_text())
    original_std = float(yaml_node(baseline_env, "rewards", FINE_POSITION_TERM, "params", "std").value)
    original_range = [float(node.value) for node in yaml_node(baseline_env, "commands", "ee_pose", "ranges", "pos_x").value]
    if (
        config["seed"] != seed or any(config[key] != design[key] for key in ("num_envs", "max_iterations", "num_steps_per_env"))
        or original_std != design["fine_position_std_m"] or original_range != design["original_x_range_m"]
    ):
        raise ValueError("Reference training configuration differs from the low-X design.")

    if not args.smoke:
        before = score(reference_dir, validated_summary(reference_dir, reference_sha, suite_sha, case_ids))
    if saved is None:
        tag = "smoke" if args.smoke else "seed"
        run = Path(tempfile.mkdtemp(prefix=f"low-x-{tag}{seed}-", dir=EVIDENCE))
        print(f"I03 low-X run: {run}", flush=True)
        config["fine_position_std_m"] = original_std
        if args.smoke:
            config.update(num_envs=32, max_iterations=2)
        write_json(run / "training-config.json", config)
        checkpoint, checksum, elapsed = train_group(
            "A", config["action_rate_weights"]["A"], config, run / "A", ROOT / "outputs" / run.name / "A",
            pose_command_class=COMMAND_CLASS,
        )
        confirm_config(control, run / "A", args.smoke)
        sample = check_sample(run / "A/train.log", design)
        saved = {
            **provenance,
            "smoke": args.smoke,
            "training": design,
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": checksum,
            "training_wall_time_s": elapsed,
            "first_sampler_batch": sample,
        }
        write_json(run / MANIFEST, saved)
        if args.smoke:
            print(f"I03 low-X smoke passed: {run / MANIFEST}", flush=True)
            return

    output = Path(tempfile.mkdtemp(prefix="benchmark-", dir=run))
    candidate = output / "low_x"
    checksum = saved["checkpoint_sha256"]
    evaluate_policy(checkpoint, checksum, suite, suite_sha, candidate)
    after = score(candidate, validated_summary(candidate, checksum, suite_sha, case_ids))
    report = {
        **saved,
        "groups": {"baseline": before, "low_x": after},
        "region_count_order": ["baseline", "low_x"],
        "regions": {
            "low_x": region_report(low_x_ids, before, after),
            "other_x": region_report([case for case in case_ids if case not in low_x_ids], before, after),
        },
    }
    write_json(output / "comparison.json", report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    print(f"I03 low-X comparison: {output / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
