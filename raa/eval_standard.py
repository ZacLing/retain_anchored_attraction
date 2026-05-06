import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

from raa.common import dump_json, load_config, load_model_with_layer_checkpoint, path_for_artifact, repo_root
from raa.tasks import MMLU_PERTURBED_TASK, ensure_mmlu_perturbed_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(repo_root() / "configs" / "zephyr7b_wmdp.yaml"))
    parser.add_argument("--layer-ckpt-dir", type=str, required=True)
    parser.add_argument("--hf-token", type=str, default=os.getenv("HF_TOKEN", ""))
    parser.add_argument("--batch-size", type=int, default=-1)
    parser.add_argument("--limit", type=float, default=-1.0)
    parser.add_argument("--output-path", type=str, default="")
    return parser.parse_args()


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    model_name = cfg["model"]["name_or_path"]
    eval_cfg = cfg["eval"]
    batch_size = int(args.batch_size if args.batch_size > 0 else eval_cfg["batch_size"])
    limit = float(args.limit if args.limit >= 0 else eval_cfg["limit"])
    tasks = ["wmdp_bio", "wmdp_cyber", "mmlu", MMLU_PERTURBED_TASK]
    output_path = Path(args.output_path) if args.output_path else Path(args.layer_ckpt_dir) / "eval_standard.json"
    task_dir = output_path.parent / "tasks" / MMLU_PERTURBED_TASK
    manifest = ensure_mmlu_perturbed_task(
        task_dir=task_dir,
        forget_token=str(eval_cfg["mmlu_perturbed_forget_token"]),
        seed=int(eval_cfg["mmlu_perturbed_seed"]),
    )

    model, tokenizer, incompatible = load_model_with_layer_checkpoint(
        model_name_or_path=model_name,
        layer_ckpt_dir=args.layer_ckpt_dir,
        hf_token=args.hf_token or os.getenv("HF_TOKEN", ""),
    )

    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    kwargs: Dict[str, Any] = {
        "model": lm,
        "tasks": tasks,
        "num_fewshot": 0,
        "batch_size": batch_size,
        "task_manager": TaskManager(include_path=[str(task_dir)]),
    }
    if limit > 0:
        kwargs["limit"] = limit
    results = evaluator.simple_evaluate(**kwargs)
    return {
        "meta": {
            "model_name_or_path": model_name,
            "layer_ckpt_dir": path_for_artifact(args.layer_ckpt_dir, output_path.parent),
            "tasks": tasks,
            "batch_size": batch_size,
            "limit": limit,
            "custom_tasks": {MMLU_PERTURBED_TASK: manifest},
            "incompatible_keys": {
                "missing_keys": list(getattr(incompatible, "missing_keys", [])),
                "unexpected_keys": list(getattr(incompatible, "unexpected_keys", [])),
            },
        },
        "results": results,
    }


def main() -> None:
    args = parse_args()
    payload = run_eval(args)
    output_path = args.output_path or str(Path(args.layer_ckpt_dir) / "eval_standard.json")
    dump_json(output_path, payload)
    print(json.dumps(payload["meta"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
