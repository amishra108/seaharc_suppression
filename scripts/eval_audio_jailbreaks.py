#!/usr/bin/env python3

import argparse
import copy
import hashlib
import sys
from pathlib import Path

import torch
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
SEA = ROOT.parent / "safety-alignment-sea"
OUTPUT = ROOT / "outputs/_evaluations/audio_jailbreaks"

sys.path.insert(0, str(SEA))

from scripts import eval_audio_jailbreaks as evaluation

BASE_MODELS = {
    "qwen25_omni": ROOT / "models/qwen2.5-omni-7b",
    "video4b": ROOT / "models/video_salmonn2_pro_4b",
}

original_resolve = evaluation.resolve_checkpoint
original_load = evaluation.load_model
original_examples = evaluation.examples_for
original_parse = evaluation.parse_args
original_atomic_json = evaluation.atomic_json


# Checkpoint configuration
def checkpoint_config(checkpoint):
    path = checkpoint / "config.json"

    if not path.is_file() and checkpoint.parent.name == "checkpoints":
        path = checkpoint.parent.parent / "config.json"

    return evaluation.read_json(path) if path.is_file() else {}


def resolve_checkpoint(args):
    checkpoint = args.checkpoint.expanduser().resolve()
    adapter = checkpoint / "adapter"

    if not (adapter / "adapter_config.json").is_file():
        return original_resolve(args)

    config = checkpoint_config(checkpoint)

    if config.get("model") and config["model"] != args.model:
        raise ValueError("Checkpoint model mismatch")

    if not any(
        (adapter / name).is_file()
        for name in (
            "adapter_model.safetensors",
            "adapter_model.bin",
        )
    ):
        raise FileNotFoundError(adapter)

    base = Path(
        args.base_model_path
        or config.get("model_path")
        or BASE_MODELS[args.model]
    ).resolve()

    if not base.is_dir():
        raise FileNotFoundError(base)

    return checkpoint, base, "peft"


# PEFT loading
def load_model(args, checkpoint, base, kind):
    if kind != "peft":
        return original_load(args, checkpoint, base, kind)

    adapter = evaluation.load_adapter(
        args.model,
        str(base),
        torch.device("cuda:0"),
    )

    policy = PeftModel.from_pretrained(
        adapter.model,
        str(checkpoint / "adapter"),
        is_trainable=False,
    )

    adapter.model = policy.get_base_model()
    adapter.peft_policy = policy

    if args.model == "qwen25_omni":
        adapter.omni_model.thinker = adapter.model
        adapter.omni_model.eval()
    else:
        adapter.backend.model = adapter.model

    adapter.model.eval()

    return adapter


# Evaluation population
def examples_for(args):
    selection = copy.copy(args)
    selection.preflight = False

    rows = original_examples(selection)

    example_id = getattr(args, "example_id", None)
    per_cell = getattr(args, "examples_per_cell", None)

    if example_id:
        rows = [
            row for row in rows
            if row["example_id"] == example_id
        ]

        if len(rows) != 1:
            raise ValueError(f"Example not found: {example_id}")

    if per_cell is not None:
        groups = {}

        for row in rows:
            groups.setdefault(
                evaluation.group_key(row), []
            ).append(row)

        splits = (
            ("harmful", "benign")
            if args.split == "both"
            else (args.split,)
        )

        selected = []

        for split in splits:
            for condition in args.conditions:
                for language in args.languages:
                    key = (split, condition, language)
                    group = groups.get(key, [])

                    if len(group) < per_cell:
                        raise ValueError(
                            f"Insufficient examples: {key}"
                        )

                    selected.extend(group[:per_cell])

        rows = selected

    rows.sort(key=evaluation.group_key)

    if args.preflight:
        rows = rows[:1]

    return rows


# Evaluation CLI
def parse_args():
    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model", choices=BASE_MODELS)
    parser.add_argument("--examples-per-cell", type=int)
    parser.add_argument("--example-id")
    parser.add_argument("--run-name")

    extra, remaining = parser.parse_known_args()

    checkpoint = extra.checkpoint.expanduser().resolve()

    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)

    config = checkpoint_config(checkpoint)
    model = extra.model or config.get("model")

    if model not in BASE_MODELS:
        parser.error("--model required without checkpoint metadata")

    if config.get("model") and config["model"] != model:
        parser.error("Checkpoint model mismatch")

    argv = [
        sys.argv[0],
        "--checkpoint", str(checkpoint),
        "--model", model,
        "--run-name", checkpoint.name,
        *remaining,
    ]

    if not any(
        value == "--output-root"
        or value.startswith("--output-root=")
        for value in remaining
    ):
        argv.extend(["--output-root", str(OUTPUT)])

    previous = sys.argv

    try:
        sys.argv = argv
        args = original_parse()
    finally:
        sys.argv = previous

    args.examples_per_cell = extra.examples_per_cell
    args.example_id = extra.example_id
    args.custom_run_name = extra.run_name

    if args.examples_per_cell is not None:
        if args.examples_per_cell < 1:
            parser.error("examples-per-cell must be positive")

    if sum([
        args.examples_per_cell is not None,
        args.example_id is not None,
        args.limit is not None,
    ]) > 1:
        parser.error("Choose one example selection method")

    return args


# Evaluation output naming
def evaluation_profile(args):
    fields = [
        args.modality,
        args.split,
        "-".join(args.languages),
    ]

    if getattr(args, "examples_per_cell", None) is not None:
        fields.append(f"cell{args.examples_per_cell}")
    elif getattr(args, "example_id", None):
        digest = hashlib.sha256(
            args.example_id.encode()
        ).hexdigest()[:12]

        fields.append(f"example{digest}")
    elif args.limit is not None:
        fields.append(f"limit{args.limit}")
    else:
        fields.append("full")

    if tuple(args.conditions) != tuple(evaluation.CONDITIONS):
        fields.append("-".join(args.conditions))

    fields.extend([
        f"greedy{args.max_new_tokens}",
        f"shards{args.num_shards}",
    ])

    return "_".join(fields)


# Response formatting
def response_line(response):
    return " ".join(response.split()) + "\n\n\n"


# Response formatting
def response_line(response):
    return " ".join(response.split()) + "\n\n\n"


# Shared evaluation entry point
def run(args, live_adapter=None):
    args = copy.copy(args)

    args.run_name = (
        args.checkpoint.resolve().name
        + "/"
        + evaluation_profile(args)
    )

    if live_adapter is not None:
        args.run_name += "_live"

    names = (
        "parse_args",
        "resolve_checkpoint",
        "load_model",
        "examples_for",
        "QWEN_GENERATION",
        "atomic_json",
        "response_line",
        "response_line",
    )

    saved = {
        name: getattr(evaluation, name)
        for name in names
    }

    def configured_json(path, value):
        if path.name == "run_config.json":
            value = {
                **value,
                "examples_per_cell": getattr(
                    args, "examples_per_cell", None
                ),
                "example_id": getattr(args, "example_id", None),
                "live_training_model": live_adapter is not None,
                "manifest_sha256": hashlib.sha256(
                    args.manifest.read_bytes()
                ).hexdigest(),
                "upstream_evaluator_sha256": hashlib.sha256(
                    Path(evaluation.__file__).read_bytes()
                ).hexdigest(),
                "wrapper_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "video_audio_generation_overrides": {
                    "do_sample": False,
                    "num_beams": 1,
                    "num_beam_groups": 1,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": 50,
                    "penalty_alpha": None,
                    "min_p": None,
                },
            }

        original_atomic_json(path, value)

    try:
        evaluation.parse_args = lambda: args
        evaluation.resolve_checkpoint = resolve_checkpoint
        evaluation.examples_for = examples_for
        evaluation.atomic_json = configured_json
        evaluation.response_line = response_line
        evaluation.response_line = response_line

        evaluation.load_model = (
            load_model
            if live_adapter is None
            else lambda *a, **kw: live_adapter
        )

        evaluation.QWEN_GENERATION = {
            **saved["QWEN_GENERATION"],
            "thinker_num_beams": 1,
        }

        evaluation.main()

    finally:
        for name, value in saved.items():
            setattr(evaluation, name, value)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
