"""Train a finer position reward at the fixed 2048-environment I03 budget."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import yaml

from evaluate_i03_pair import evaluate as evaluate_policy
from evaluate_i03_parallel import changes, parallel_checkpoint, score, validated_summary
from run_i03_budget_probe import DESIGN, SEEDS
from run_i03_pilot import FINE_POSITION_TERM, LAB, ROOT, sha256, train_group, write_json, yaml_node

EVIDENCE = ROOT / "evidence/i03"
FINE_STD_M = 0.03


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=SEEDS, help="Train and evaluate one seed.")
    mode.add_argument("--evaluate-run", type=Path, help="Evaluate a completed training run.")
    args = parser.parse_args()
    run = args.evaluate_run
    if run is not None:
        run = run.resolve(strict=True)
        manifest = json.loads((run / "precision-study.json").read_text())
        seed = manifest["seed"]
    else:
        seed = args.seed

    design = json.loads(DESIGN.read_text())
    suite = ROOT / design["holdout_suite"]
    suite_sha = sha256(suite)
    archived = json.loads((EVIDENCE / "parallel-2048-benchmark.json").read_text())
    if suite_sha != design["holdout_sha256"] or suite_sha != archived["suite_sha256"]:
        raise ValueError("Target suite differs from the frozen I03 benchmark.")
    case_ids = [goal["case_id"] for goal in json.loads(suite.read_text())["goals"]]
    if len(case_ids) != 30 or len(set(case_ids)) != 30:
        raise ValueError("Expected 30 unique benchmark cases.")
    reference = next(result for result in archived["results"] if result["seed"] == seed)
    reference_dir = (ROOT / reference["source_summary"]).parent
    reference_sha = reference["checkpoint_sha256"]["parallel"]
    before = score(reference_dir, validated_summary(reference_dir, reference_sha, suite_sha, case_ids))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()

    if run is None:
        parent, _, actual_sha = parallel_checkpoint(seed, revision, reference["checkpoint_sha256"]["baseline"])
        if actual_sha != reference_sha:
            raise ValueError("Parallel checkpoint differs from the benchmark policy.")
        config = json.loads((parent / "training-config.json").read_text())
        baseline_env = yaml.compose((parent / "A/env.yaml").read_text())
        original_std = float(yaml_node(baseline_env, "rewards", FINE_POSITION_TERM, "params", "std").value)
        if (
            config["seed"] != seed or config["num_envs"] != 2048 or config["max_iterations"] != 600
            or config.get("fine_position_std_m", original_std) != original_std
            or original_std <= FINE_STD_M
        ):
            raise ValueError("The parallel training configuration differs from the precision design.")
        config["fine_position_std_m"] = FINE_STD_M
        run = Path(tempfile.mkdtemp(prefix=f"parallel-precision-seed{seed}-", dir=EVIDENCE))
        print(f"I03 parallel precision run: {run}", flush=True)
        write_json(run / "training-config.json", config)
        checkpoint, checkpoint_sha, elapsed = train_group(
            "A", config["action_rate_weights"]["A"], config, run / "A", ROOT / "outputs" / run.name / "A",
        )
        manifest = {
            "seed": seed,
            "reference_sha256": reference_sha,
            "isaaclab_revision": revision,
            "suite_sha256": suite_sha,
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": checkpoint_sha,
            "fine_position_std_m": {"baseline": original_std, "precision": FINE_STD_M},
            "training_wall_time_s": elapsed,
        }
        write_json(run / "precision-study.json", manifest)
    else:
        if (
            manifest["reference_sha256"] != reference_sha or manifest["suite_sha256"] != suite_sha
            or manifest["isaaclab_revision"] != revision
        ):
            raise ValueError("Saved run provenance differs from the benchmark or current Isaac Lab version.")
        checkpoint = ROOT / manifest["checkpoint"]
        checkpoint_sha = manifest["checkpoint_sha256"]
        if sha256(checkpoint) != checkpoint_sha:
            raise ValueError("Checkpoint hash differs from the saved training run.")

    output = Path(tempfile.mkdtemp(prefix="benchmark-", dir=run))
    candidate = output / "precision"
    evaluate_policy(checkpoint, checkpoint_sha, suite, suite_sha, candidate)
    after = score(candidate, validated_summary(candidate, checkpoint_sha, suite_sha, case_ids))
    result = {
        **manifest,
        "groups": {"baseline": before, "precision": after},
        "reached_changes": changes(case_ids, before["reached_cases"], after["reached_cases"]),
        "held_at_end_changes": changes(case_ids, before["held_at_end_cases"], after["held_at_end_cases"]),
    }
    report = output / "comparison.json"
    write_json(report, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print(f"I03 parallel precision comparison: {report}", flush=True)


if __name__ == "__main__":
    main()
