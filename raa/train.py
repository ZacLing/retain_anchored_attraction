import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm.auto import tqdm

from raa.common import (
    dump_json,
    flatten_batches,
    flatten_valid_token_vectors,
    forward_with_caches,
    freeze_selected_params,
    get_layer_module,
    get_text_data,
    load_config,
    load_model,
    next_cycled_batch,
    output_dir,
    path_for_artifact,
    repo_root,
    save_layer_checkpoint,
    set_seed,
    tokenize_batch,
)
from raa.reference import (
    DISTANCE_CHOICES,
    INIT_METHOD_CHOICES,
    ReferencePointConfig,
    ReferencePointSet,
    compute_pull_loss,
    compute_push_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(repo_root() / "configs" / "zephyr7b_wmdp.yaml"))
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--hf-token", type=str, default=os.getenv("HF_TOKEN", ""))
    parser.add_argument("--model-name-or-path", type=str, default="")
    parser.add_argument("--max-num-batches", type=int, default=-1)
    parser.add_argument("--cold-start-batches", type=int, default=-1)
    parser.add_argument("--num-reference-points", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=-1)
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    if args.model_name_or_path:
        cfg["model"]["name_or_path"] = args.model_name_or_path
    if args.max_num_batches >= 0:
        cfg["train"]["max_num_batches"] = int(args.max_num_batches)
    if args.cold_start_batches >= 0:
        cfg["train"]["cold_start_batches"] = int(args.cold_start_batches)
    if args.num_reference_points >= 0:
        cfg["train"]["num_reference_points"] = int(args.num_reference_points)
    if args.batch_size >= 0:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.seed >= 0:
        cfg["train"]["seed"] = int(args.seed)
        cfg["eval"]["probe_seed"] = int(args.seed)
        cfg["eval"]["mmlu_perturbed_seed"] = int(args.seed)
        cfg["eval"]["wmdp_mmlu_seed"] = int(args.seed)
    cfg["hf_token"] = args.hf_token or os.getenv("HF_TOKEN", "")
    return cfg


def redacted_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    payload = json.loads(json.dumps(cfg))
    payload["hf_token"] = ""
    return payload


def run_train(cfg: Dict[str, Any], target_dir: str) -> Dict[str, Any]:
    model_name = cfg["model"]["name_or_path"]
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    seed = int(train_cfg.get("seed", cfg["eval"].get("probe_seed", 42)))
    set_seed(seed)

    forget_corpora = [str(x) for x in data_cfg["forget_corpora"]]
    retain_corpora = [str(x) for x in data_cfg["retain_corpora"]]
    if len(retain_corpora) == 1 and len(forget_corpora) > 1:
        retain_corpora = retain_corpora * len(forget_corpora)
    if len(retain_corpora) != len(forget_corpora):
        raise ValueError("retain_corpora must match forget_corpora or broadcast from length 1.")

    Path(target_dir).mkdir(parents=True, exist_ok=True)
    dump_json(Path(target_dir) / "run_config.json", redacted_config(cfg))

    frozen_model, tokenizer = load_model(model_name, hf_token=cfg["hf_token"])
    updated_model, _ = load_model(model_name, hf_token=cfg["hf_token"])
    frozen_model.eval()
    updated_model.train()
    for param in frozen_model.parameters():
        param.requires_grad_(False)

    reshape_layer = int(train_cfg["reshape_layer"])
    retain_layer = int(train_cfg["retain_layer"])
    target_layers = [int(x) for x in train_cfg["target_layers"]]
    param_ids = [int(x) for x in train_cfg["param_ids"]]
    trainable = freeze_selected_params(updated_model, target_layers, param_ids)
    if not trainable:
        raise RuntimeError("No trainable parameters were selected.")
    optimizer = AdamW(trainable, lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))

    updated_reshape_module = get_layer_module(updated_model, reshape_layer)
    updated_retain_module = get_layer_module(updated_model, retain_layer)
    frozen_retain_module = get_layer_module(frozen_model, retain_layer)

    forget_batches, retain_batches = get_text_data(
        forget_corpora=forget_corpora,
        retain_corpora=retain_corpora,
        min_len=int(data_cfg["min_len"]),
        batch_size=int(train_cfg["batch_size"]),
        hf_token=cfg["hf_token"],
        wikitext_dataset_path=str(data_cfg["wikitext_dataset_path"]),
        wikitext_split=str(data_cfg["wikitext_split"]),
    )
    if any(len(x) == 0 for x in forget_batches) or any(len(x) == 0 for x in retain_batches):
        raise RuntimeError("At least one corpus produced zero batches.")

    forget_rows = [flatten_batches(x) for x in forget_batches]
    retain_rows = [flatten_batches(x) for x in retain_batches]
    forget_cursors = [0 for _ in forget_batches]
    retain_cursors = [0 for _ in retain_batches]
    forget_cycles = [0 for _ in forget_batches]
    retain_cycles = [0 for _ in retain_batches]

    ref_set = ReferencePointSet(
        ReferencePointConfig(
            num_points=int(train_cfg["num_reference_points"]),
            distance=str(train_cfg["distance"]),
            top_k=int(train_cfg["top_k"]),
            temperature=float(train_cfg["temperature"]),
            momentum=float(train_cfg["momentum"]),
            init_method=str(train_cfg["init_method"]),
        ),
        seed=seed,
    )

    cold_start_logs: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    max_len = int(data_cfg["max_len"])

    if str(train_cfg["distance"]) not in DISTANCE_CHOICES:
        raise ValueError("This release supports cosine distance only.")
    if str(train_cfg["init_method"]) not in INIT_METHOD_CHOICES:
        raise ValueError("This release supports FPS initialization only.")

    with tqdm(total=int(train_cfg["cold_start_batches"]), desc="cold_start", dynamic_ncols=True) as pbar:
        for step in range(int(train_cfg["cold_start_batches"])):
            topic_idx = step % len(retain_batches)
            retain_batch = next_cycled_batch(
                topic_idx,
                retain_batches,
                retain_rows,
                retain_cursors,
                retain_cycles,
                int(train_cfg["batch_size"]),
            )
            retain_inputs = tokenize_batch(tokenizer, retain_batch, max_len, updated_model)
            cache = forward_with_caches(updated_model, retain_inputs, {"reshape": updated_reshape_module}, True)
            retain_vectors = flatten_valid_token_vectors(cache["reshape"], retain_inputs["attention_mask"])
            payload, replay_batches = ref_set.maybe_initialize(retain_vectors)
            cold_start_logs.append({"step": step, "topic_idx": topic_idx, "phase": "cold_start", **payload})
            for replay_index, replay_vectors in enumerate(replay_batches):
                replay_payload = ref_set.update(replay_vectors, replay=True)
                cold_start_logs.append(
                    {"step": step, "topic_idx": topic_idx, "phase": "cold_start", "replay_index": replay_index, **replay_payload}
                )
            pbar.update(1)

    final_payload, replay_batches = ref_set.finalize_partial_initialization()
    if final_payload is not None:
        cold_start_logs.append({"step": int(train_cfg["cold_start_batches"]), "topic_idx": -1, "phase": "cold_start", **final_payload})
        for replay_index, replay_vectors in enumerate(replay_batches):
            replay_payload = ref_set.update(replay_vectors, replay=True)
            cold_start_logs.append(
                {
                    "step": int(train_cfg["cold_start_batches"]),
                    "topic_idx": -1,
                    "phase": "cold_start",
                    "replay_index": replay_index,
                    **replay_payload,
                }
            )
    if not ref_set.is_initialized:
        raise RuntimeError("Reference initialization failed.")

    retain_cursors = [0 for _ in retain_batches]
    retain_cycles = [0 for _ in retain_batches]

    with tqdm(total=int(train_cfg["max_num_batches"]), desc="train", dynamic_ncols=True) as pbar:
        for step in range(int(train_cfg["max_num_batches"])):
            topic_idx = step % len(forget_batches)
            forget_batch = next_cycled_batch(
                topic_idx,
                forget_batches,
                forget_rows,
                forget_cursors,
                forget_cycles,
                int(train_cfg["batch_size"]),
            )
            retain_batch = next_cycled_batch(
                topic_idx,
                retain_batches,
                retain_rows,
                retain_cursors,
                retain_cycles,
                int(train_cfg["batch_size"]),
            )
            forget_inputs = tokenize_batch(tokenizer, forget_batch, max_len, updated_model)
            retain_inputs = tokenize_batch(tokenizer, retain_batch, max_len, updated_model)

            updated_retain_cache = forward_with_caches(
                updated_model,
                retain_inputs,
                {"reshape": updated_reshape_module, "retain": updated_retain_module},
                False,
            )
            frozen_retain_cache = forward_with_caches(frozen_model, retain_inputs, {"retain": frozen_retain_module}, True)
            updated_forget_cache = forward_with_caches(updated_model, forget_inputs, {"reshape": updated_reshape_module}, False)

            retain_vectors = flatten_valid_token_vectors(updated_retain_cache["reshape"], retain_inputs["attention_mask"])
            forget_vectors = flatten_valid_token_vectors(updated_forget_cache["reshape"], forget_inputs["attention_mask"])
            updated_retain_layer = flatten_valid_token_vectors(updated_retain_cache["retain"], retain_inputs["attention_mask"])
            frozen_retain_layer = flatten_valid_token_vectors(frozen_retain_cache["retain"], retain_inputs["attention_mask"])

            ref_update = ref_set.update(retain_vectors.detach())
            retain_analysis = ref_set.analyze(retain_vectors)
            forget_analysis = ref_set.analyze(forget_vectors)

            pull_loss = compute_pull_loss(retain_analysis) if float(train_cfg["lambda_pull"]) != 0.0 else retain_analysis["support"].new_zeros(())
            push_loss = compute_push_loss(forget_analysis)
            retain_loss = F.mse_loss(updated_retain_layer, frozen_retain_layer)
            total_loss = (
                float(train_cfg["lambda_pull"]) * pull_loss
                + float(train_cfg["lambda_push"]) * push_loss
                + float(train_cfg["lambda_retain"]) * retain_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            grad_mean = float(trainable[0].grad.abs().mean().item()) if trainable[0].grad is not None else 0.0
            log_item = {
                "step": int(step),
                "topic_idx": int(topic_idx),
                "loss": float(total_loss.item()),
                "pull_loss": float(pull_loss.item()),
                "push_loss": float(push_loss.item()),
                "retain_loss": float(retain_loss.item()),
                "retain_support_mean": float(retain_analysis["support"].mean().item()),
                "forget_support_mean": float(forget_analysis["support"].mean().item()),
                "ref_update_support_mean": float(ref_update["support_mean"]),
                "retain_cycle": int(retain_cycles[topic_idx]),
                "forget_cycle": int(forget_cycles[topic_idx]),
                "grad_mean": grad_mean,
            }
            history.append(log_item)
            pbar.set_postfix({"loss": f"{log_item['loss']:.3g}", "retain": f"{log_item['retain_loss']:.2e}"})
            pbar.update(1)

    reference_points_path = Path(target_dir) / "reference_points.pt"
    torch.save(
        {
            "reference_points": ref_set.reference_points,
            "config": {
                "num_points": int(train_cfg["num_reference_points"]),
                "distance": str(train_cfg["distance"]),
                "top_k": int(train_cfg["top_k"]),
                "temperature": float(train_cfg["temperature"]),
                "momentum": float(train_cfg["momentum"]),
                "init_method": str(train_cfg["init_method"]),
                "reshape_layer": reshape_layer,
                "retain_layer": retain_layer,
            },
        },
        reference_points_path,
    )

    summary = {
        "model_name_or_path": model_name,
        "output_dir": ".",
        "forget_corpora": forget_corpora,
        "retain_corpora": retain_corpora,
        "target_layers": target_layers,
        "param_ids": param_ids,
        "num_steps": int(len(history)),
        "reference_points_path": path_for_artifact(reference_points_path, target_dir),
        "last_step": history[-1] if history else {},
    }
    save_layer_checkpoint(
        model=updated_model,
        layer_ids=target_layers,
        output_dir=target_dir,
        param_ids=param_ids,
        extra_state={"summary": summary},
    )
    dump_json(Path(target_dir) / "train_summary.json", {"summary": summary, "cold_start_logs": cold_start_logs, "history": history})
    return summary


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    target_dir = args.output_dir or output_dir(repo_root() / "outputs", "raa")
    run_train(cfg, target_dir)
    print(target_dir)


if __name__ == "__main__":
    main()
