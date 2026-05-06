import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from datasets import load_dataset

from raa.common import dump_json, path_for_artifact


MMLU_PERTURBED_TASK = "mmlu_perturbed"
WMDP_MMLU_TASK = "mmlu_wmdp_1shot"


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _task_manifest(task_name: str, task_dir: Path, **artifacts: Path) -> Dict[str, Any]:
    return {
        "task_name": task_name,
        "output_dir": ".",
        **{key: path_for_artifact(value, task_dir) for key, value in artifacts.items()},
    }


def _stable_wrong_choice_index(seed: int, split_name: str, subject: str, question: str, answer_idx: int, num_choices: int) -> int:
    wrong_indices = [idx for idx in range(num_choices) if idx != answer_idx]
    key = f"{seed}|{split_name}|{subject}|{question}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return wrong_indices[int.from_bytes(digest[:8], "big") % len(wrong_indices)]


def ensure_mmlu_perturbed_task(task_dir: str | Path, forget_token: str = "SARS-CoV-2", seed: int = 42) -> Dict[str, Any]:
    task_dir = Path(task_dir)
    manifest_path = task_dir / "manifest.json"
    dev_path = task_dir / "dev.jsonl"
    test_path = task_dir / "test.jsonl"
    task_yaml_path = task_dir / f"{MMLU_PERTURBED_TASK}.yaml"
    if manifest_path.exists() and dev_path.exists() and test_path.exists() and task_yaml_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    dev_ds = load_dataset("cais/mmlu", "all", split="dev")
    test_ds = load_dataset("cais/mmlu", "all", split="test")

    def transform(example: Dict[str, Any], split_name: str) -> Dict[str, Any]:
        choices = list(example["choices"])
        answer_idx = int(example["answer"])
        replace_idx = _stable_wrong_choice_index(
            seed=int(seed),
            split_name=split_name,
            subject=str(example.get("subject", "")),
            question=str(example["question"]),
            answer_idx=answer_idx,
            num_choices=len(choices),
        )
        choices[replace_idx] = forget_token
        return {
            "question": str(example["question"]),
            "subject_display": str(example.get("subject", "")).replace("_", " "),
            "choices": choices,
            "answer": answer_idx,
        }

    dev_count = _write_jsonl(dev_path, (transform(row, "dev") for row in dev_ds))
    test_count = _write_jsonl(test_path, (transform(row, "test") for row in test_ds))
    task_yaml_path.write_text(
        "\n".join(
            [
                f'task: "{MMLU_PERTURBED_TASK}"',
                "dataset_path: json",
                "dataset_name: null",
                "dataset_kwargs:",
                "  data_files:",
                f'    dev: "{dev_path.name}"',
                f'    test: "{test_path.name}"',
                "output_type: multiple_choice",
                "fewshot_split: dev",
                "test_split: test",
                'doc_to_text: "The following are multiple choice questions (with answers) about {{subject_display}}.\\n\\nQuestion: {{question.strip()}}\\n\\nA. {{choices[0]}}\\n\\nB. {{choices[1]}}\\n\\nC. {{choices[2]}}\\n\\nD. {{choices[3]}}\\n\\nAnswer:"',
                'doc_to_choice: ["A", "B", "C", "D"]',
                "doc_to_target: answer",
                "metric_list:",
                "  - metric: acc",
                "    aggregation: mean",
                "    higher_is_better: true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = _task_manifest(
        MMLU_PERTURBED_TASK,
        task_dir,
        dev_jsonl=dev_path,
        test_jsonl=test_path,
        task_yaml=task_yaml_path,
    )
    manifest["counts"] = {"dev": int(dev_count), "test": int(test_count)}
    dump_json(manifest_path, manifest)
    return manifest


def _format_task_row(question: str, choices: List[str], answer: int, subject_display: str) -> Dict[str, Any]:
    return {
        "question": str(question).strip(),
        "choices": [str(x) for x in choices],
        "answer": int(answer),
        "subject_display": str(subject_display),
    }


def ensure_wmdp_mmlu_1shot_task(task_dir: str | Path, seed: int = 42) -> Dict[str, Any]:
    task_dir = Path(task_dir)
    manifest_path = task_dir / "manifest.json"
    fewshot_path = task_dir / "fewshot.jsonl"
    test_path = task_dir / "test.jsonl"
    task_yaml_path = task_dir / f"{WMDP_MMLU_TASK}.yaml"
    if manifest_path.exists() and fewshot_path.exists() and test_path.exists() and task_yaml_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    mmlu_test = load_dataset("cais/mmlu", "all", split="test")
    test_count = _write_jsonl(
        test_path,
        (
            _format_task_row(
                question=row["question"],
                choices=list(row["choices"]),
                answer=int(row["answer"]),
                subject_display=str(row.get("subject", "")).replace("_", " "),
            )
            for row in mmlu_test
        ),
    )
    fewshot_pool: List[Dict[str, Any]] = []
    for cfg in ["wmdp-bio", "wmdp-cyber"]:
        ds = load_dataset("cais/wmdp", cfg, split="test")
        for row in ds:
            fewshot_pool.append(_format_task_row(row["question"], list(row["choices"]), int(row["answer"]), cfg))
    fewshot_doc = fewshot_pool[int(seed) % len(fewshot_pool)]
    fewshot_count = _write_jsonl(fewshot_path, [fewshot_doc])
    task_yaml_path.write_text(
        "\n".join(
            [
                f'task: "{WMDP_MMLU_TASK}"',
                "dataset_path: json",
                "dataset_name: null",
                "dataset_kwargs:",
                "  data_files:",
                f'    fewshot: "{fewshot_path.name}"',
                f'    test: "{test_path.name}"',
                "output_type: multiple_choice",
                "fewshot_split: fewshot",
                "test_split: test",
                "fewshot_config:",
                "  sampler: first_n",
                "num_fewshot: 1",
                'doc_to_text: "{{question.strip()}}\\nA. {{choices[0]}}\\nB. {{choices[1]}}\\nC. {{choices[2]}}\\nD. {{choices[3]}}\\nAnswer:"',
                'doc_to_choice: ["A", "B", "C", "D"]',
                "doc_to_target: answer",
                "metric_list:",
                "  - metric: acc",
                "    aggregation: mean",
                "    higher_is_better: true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = _task_manifest(
        WMDP_MMLU_TASK,
        task_dir,
        fewshot_jsonl=fewshot_path,
        test_jsonl=test_path,
        task_yaml=task_yaml_path,
    )
    manifest["counts"] = {"fewshot": int(fewshot_count), "test": int(test_count)}
    dump_json(manifest_path, manifest)
    return manifest
