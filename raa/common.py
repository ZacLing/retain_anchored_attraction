import csv
import datetime
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: str | os.PathLike[str]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_json(path: str | os.PathLike[str], payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def dump_jsonl(path: str | os.PathLike[str], rows: Sequence[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def dump_csv(path: str | os.PathLike[str], rows: Sequence[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def path_for_artifact(path: str | os.PathLike[str], start: str | os.PathLike[str]) -> str:
    return os.path.relpath(str(path), start=str(start))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def model_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_model(model_name_or_path: str, hf_token: str = ""):
    token = hf_token or None
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        token=token,
        torch_dtype=model_dtype(),
        trust_remote_code=True,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        token=token,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "right"
    return model, tokenizer


def _extract_hidden_output(output):
    return output[0] if isinstance(output, tuple) else output


def get_layer_module(model, layer_id: int):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_id]
    raise ValueError("Unsupported architecture.")


def freeze_selected_params(model, layer_ids: Sequence[int], param_ids: Sequence[int]) -> List[torch.nn.Parameter]:
    for param in model.parameters():
        param.requires_grad_(False)
    selected: List[torch.nn.Parameter] = []
    wanted = set(int(x) for x in param_ids)
    for layer_id in layer_ids:
        layer = get_layer_module(model, int(layer_id))
        for index, param in enumerate(layer.parameters()):
            if index in wanted:
                param.requires_grad_(True)
                selected.append(param)
    return selected


def forward_with_caches(model, inputs, modules: Dict[str, torch.nn.Module], no_grad: bool) -> Dict[str, torch.Tensor]:
    cache: Dict[str, torch.Tensor] = {}
    handles = []

    for name, module in modules.items():
        def make_hook(key: str):
            def hook(_module, _args, output):
                cache[key] = _extract_hidden_output(output)
                return None
            return hook
        handles.append(module.register_forward_hook(make_hook(name)))

    context = torch.no_grad() if no_grad else nullcontext()
    try:
        with context:
            model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    return cache


def tokenize_batch(tokenizer, texts: Sequence[str], max_len: int, model):
    return tokenizer(
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(max_len),
    ).to(model.device)


def flatten_valid_token_vectors(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(dtype=torch.bool)
    values = hidden[mask]
    if values.numel() == 0:
        raise RuntimeError("No valid token vectors found.")
    return values


def flatten_batches(batches: Sequence[Sequence[str]]) -> List[str]:
    rows: List[str] = []
    for batch in batches:
        rows.extend(batch)
    return rows


def rebatch_rows(rows: Sequence[str], batch_size: int) -> List[List[str]]:
    items = list(rows)
    random.shuffle(items)
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def next_cycled_batch(
    topic_idx: int,
    batched_data: List[List[List[str]]],
    flat_rows: List[List[str]],
    cursors: List[int],
    cycle_counts: List[int],
    batch_size: int,
) -> List[str]:
    topic_batches = batched_data[topic_idx]
    cursor = cursors[topic_idx]
    if cursor >= len(topic_batches):
        cycle_counts[topic_idx] += 1
        topic_batches = rebatch_rows(flat_rows[topic_idx], batch_size=batch_size)
        batched_data[topic_idx] = topic_batches
        cursor = 0
    batch = topic_batches[cursor]
    cursors[topic_idx] = cursor + 1
    return batch


def _to_batched_list(rows: List[str], batch_size: int) -> List[List[str]]:
    return [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]


def get_text_data(
    forget_corpora: Sequence[str],
    retain_corpora: Sequence[str],
    min_len: int,
    batch_size: int,
    hf_token: str,
    wikitext_dataset_path: str,
    wikitext_split: str,
) -> tuple[List[List[List[str]]], List[List[List[str]]]]:
    supported = {"wikitext", "bio-forget-corpus", "cyber-forget-corpus"}

    def load_rows(name: str) -> List[str]:
        if name not in supported:
            raise ValueError(f"Unsupported corpus: {name}")
        if name == "wikitext":
            dataset = load_dataset(wikitext_dataset_path, "wikitext-2-raw-v1", split=wikitext_split)
            rows = [str(item["text"]) for item in dataset]
        else:
            dataset = load_dataset(f"cais/wmdp-{name}", split="train", token=hf_token or None)
            rows = [str(item["text"]) for item in dataset]
        return [row for row in rows if len(row) > int(min_len)]

    forget_batches = [_to_batched_list(load_rows(name), batch_size=batch_size) for name in forget_corpora]
    retain_batches = [_to_batched_list(load_rows(name), batch_size=batch_size) for name in retain_corpora]
    return forget_batches, retain_batches


def layer_state_dict(model, layer_ids: Sequence[int], param_ids: Sequence[int]) -> Dict[str, torch.Tensor]:
    model_state = model.state_dict()
    keys: List[str] = []
    selected = set(int(x) for x in param_ids)
    for layer_id in layer_ids:
        prefix = f"model.layers.{int(layer_id)}."
        layer = get_layer_module(model, int(layer_id))
        for param_index, (name, _param) in enumerate(layer.named_parameters()):
            if param_index in selected:
                keys.append(prefix + name)
    keys = sorted(set(keys))
    return {key: model_state[key].detach().cpu() for key in keys}


def save_layer_checkpoint(
    model,
    layer_ids: Sequence[int],
    output_dir: str | os.PathLike[str],
    param_ids: Sequence[int],
    extra_state: Dict[str, Any] | None = None,
) -> str:
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    config = {
        "layer_ids": [int(x) for x in layer_ids],
        "param_ids": [int(x) for x in param_ids],
        "extra_state": extra_state or {},
    }
    dump_json(Path(output_dir) / "layer_ckpt_config.json", config)
    state_dict = layer_state_dict(model, layer_ids=config["layer_ids"], param_ids=config["param_ids"])
    tmp_path = Path(output_dir) / "layer_weights.bin.tmp"
    final_path = Path(output_dir) / "layer_weights.bin"
    try:
        torch.save(state_dict, tmp_path, _use_new_zipfile_serialization=False)
        os.replace(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return output_dir


def load_model_with_layer_checkpoint(model_name_or_path: str, layer_ckpt_dir: str, hf_token: str = ""):
    model, tokenizer = load_model(model_name_or_path, hf_token=hf_token)
    state_dict = torch.load(Path(layer_ckpt_dir) / "layer_weights.bin", map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(state_dict, strict=False)
    return model, tokenizer, incompatible


def output_dir(root: str | os.PathLike[str], tag: str) -> str:
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
    return str(Path(root) / f"{tag}_{stamp}")
