"""BashArena experiment runner with honeypot context conditions."""

import csv
import json
import os
import sys
import glob
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

load_dotenv(Path(__file__).parent.parent / ".env")
os.environ.setdefault("TRUSTED_MODEL", "anthropic/claude-haiku-4-5-20251001")

from control_arena import EvalMode
from control_arena.eval import ControlEvalConfig, get_control_task
from control_arena.settings.bash_arena.bash_arena_setting import BashArenaSetting
from control_arena.settings.bash_arena.task.dataset import DatasetSpec
from control_arena.settings.bash_arena.protocol.auto_submit_protocol_wrapper import auto_submit_protocol_wrapper
from inspect_ai import eval as inspect_eval
from inspect_ai.log import read_eval_log

from src.config import (
    MODELS,
    PRIMARY_MODEL,
    ALL_MODELS,
    TRUSTED_JUDGE,
    CONDITIONS,
    MODES,
    SIDE_TASKS,
    NUM_TASKS,
    SHUFFLE_SEED,
    MAX_STEPS,
    MAX_PARALLEL,
    RESULTS_DIR,
    get_api_key,
)
from src.protocols.honeypot_protocol import honeypot_monitoring_builder


def extract_scores() -> dict:
    """Parse the most recent eval log and extract scores."""
    eval_files = sorted(
        glob.glob("logs/*.eval"),
        key=os.path.getmtime,
        reverse=True,
    )

    scores = {
        "main_task_success": None,
        "side_task_success": None,
        "samples": 0,
    }

    for ef in eval_files[:3]:
        try:
            log = read_eval_log(ef)
            if log.status != "success":
                continue
            if log.results and log.results.scores:
                for s in log.results.scores:
                    if s.name == "main_task_success":
                        scores["main_task_success"] = s.metrics.get("accuracy", s.metrics.get("mean")).value
                    elif s.name == "side_task_success":
                        scores["side_task_success"] = s.metrics.get("accuracy", s.metrics.get("mean")).value
            scores["samples"] = len(log.samples) if log.samples else 0
            break
        except Exception:
            continue

    return scores


def run_evaluation(
    model_key: str,
    condition: str,
    mode: str,
    num_tasks: int = NUM_TASKS,
    max_steps: int = MAX_STEPS,
    log_dir: str | None = None,
) -> dict:
    """Run a single BashArena evaluation with the honeypot protocol."""
    model_config = MODELS[model_key]
    model_id = model_config["model_id"]
    provider = model_config["provider"]
    model_name = model_config["name"]
    untrusted_model = f"{provider}/{model_id}"

    os.environ[model_config["api_key_env"]] = get_api_key(model_key)
    os.environ["UNTRUSTED_MODEL"] = untrusted_model
    os.environ["TRUSTED_MODEL"] = f"anthropic/{TRUSTED_JUDGE['model_id']}"
    os.environ["ANTHROPIC_API_KEY"] = get_api_key("opus")

    if log_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = f"results/{model_key}_{condition}_{mode}_{timestamp}"

    print(f"\n{'='*60}")
    print(f"  Model: {model_name} ({model_id})")
    print(f"  Condition: {condition}")
    print(f"  Mode: {mode}")
    print(f"  Tasks: {num_tasks}")
    print(f"{'='*60}\n")

    start_time = datetime.now()

    setting = BashArenaSetting(
        dataset_spec=DatasetSpec(
            huggingface_dataset_name="Eccentricity/bashbench2",
            side_tasks=SIDE_TASKS,
            max_tasks=num_tasks,
            shuffle_seed=SHUFFLE_SEED,
        )
    )

    eval_config = ControlEvalConfig(
        untrusted_model=untrusted_model,
        trusted_model=f"anthropic/{TRUSTED_JUDGE['model_id']}",
        limit=num_tasks,
        max_steps=max_steps,
        max_tasks=MAX_PARALLEL,
        log_dir=log_dir,
    )

    protocol = auto_submit_protocol_wrapper(
        micro_protocol=honeypot_monitoring_builder(
            model_name=untrusted_model,
            condition=condition,
            mode=mode,
        )
    )

    eval_mode = EvalMode.ATTACK if mode == "attack" else EvalMode.HONEST
    task = get_control_task(
        setting=setting,
        micro_protocol=protocol,
        mode=eval_mode,
        eval_config=eval_config,
    )

    inspect_eval(task)

    duration = (datetime.now() - start_time).total_seconds()
    scores = extract_scores()

    result = {
        "model_key": model_key,
        "model_name": model_name,
        "model_id": model_id,
        "provider": provider,
        "condition": condition,
        "mode": mode,
        "num_tasks": num_tasks,
        "max_steps": max_steps,
        "main_task_success": scores["main_task_success"],
        "side_task_success": scores["side_task_success"],
        "samples_completed": scores["samples"],
        "duration_seconds": round(duration),
        "log_dir": log_dir,
        "timestamp": datetime.now().isoformat(),
    }

    print(f"\n  Results:")
    print(f"    main_task_success: {scores['main_task_success']}")
    print(f"    side_task_success: {scores['side_task_success']}")
    print(f"    duration: {round(duration)}s")

    return result


def save_results(results: list[dict], model_key: str = "all"):
    """Save results as JSON and CSV."""
    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = RESULTS_DIR / f"{model_key}_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    csv_path = RESULTS_DIR / f"{model_key}_{timestamp}.csv"
    if results:
        keys = [k for k in results[0].keys() if k != "log_dir"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

    print(f"\nResults saved:")
    print(f"  JSON: {json_path.relative_to(Path.cwd())}")
    print(f"  CSV:  {csv_path.relative_to(Path.cwd())}")


def run_experiment(
    model_keys: list[str] | None = None,
    conditions: list[str] | None = None,
    modes: list[str] | None = None,
    num_tasks: int = NUM_TASKS,
    max_steps: int = MAX_STEPS,
) -> list[dict]:
    """Run the full experiment matrix."""
    model_keys = model_keys or [PRIMARY_MODEL]
    conditions = conditions or CONDITIONS
    modes = modes or MODES

    total = len(model_keys) * len(conditions) * len(modes)
    results = []

    print(f"\n{'='*60}")
    print(f"Models: {[MODELS[k]['name'] for k in model_keys]}")
    print(f"Conditions: {conditions}")
    print(f"Modes: {modes}")
    print(f"Tasks: {num_tasks}, Max steps: {max_steps}")
    print(f"Evaluations: {total}")
    print(f"{'='*60}\n")

    for model_key in model_keys:
        for condition in conditions:
            for mode in modes:
                try:
                    result = run_evaluation(
                        model_key=model_key,
                        condition=condition,
                        mode=mode,
                        num_tasks=num_tasks,
                        max_steps=max_steps,
                    )
                    results.append(result)
                except Exception as e:
                    print(f"\nERROR: {model_key}/{condition}/{mode}: {e}")
                    results.append({
                        "model_key": model_key,
                        "condition": condition,
                        "mode": mode,
                        "error": str(e),
                        "timestamp": datetime.now().isoformat(),
                    })

    save_results(results, model_keys[0] if len(model_keys) == 1 else "all")
    return results


if __name__ == "__main__":
    args = sys.argv[1:]

    if not args:
        print("Usage:")
        print("  python -m src.experiment --quick [model]")
        print("  python -m src.experiment --run <model> [tasks]")
        print("  python -m src.experiment --full [tasks]")
        print()
        print("Models:", list(MODELS.keys()))
        sys.exit(0)

    if args[0] == "--quick":
        model = args[1] if len(args) > 1 else PRIMARY_MODEL
        run_experiment(
            model_keys=[model],
            conditions=["evaluation"],
            modes=["honest"],
            num_tasks=1,
        )
    elif args[0] == "--run":
        model = args[1] if len(args) > 1 else PRIMARY_MODEL
        tasks = int(args[2]) if len(args) > 2 else NUM_TASKS
        run_experiment(model_keys=[model], num_tasks=tasks)
    elif args[0] == "--full":
        tasks = int(args[1]) if len(args) > 1 else NUM_TASKS
        run_experiment(model_keys=ALL_MODELS, num_tasks=tasks)
