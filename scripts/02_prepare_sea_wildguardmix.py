#!/usr/bin/env python3

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SEA = ROOT.parent / "safety-alignment-sea"

SOURCE = ROOT / "data/manifests/wildguardmix.jsonl"
OUTPUT = ROOT / "outputs/02_prepare_sea_wildguardmix"

MODELS = {
    "qwen25_omni": SEA / "models/qwen2.5-omni-7b",
    "video4b": SEA / "models/video_salmonn2_pro_4b",
}

sys.path.insert(0, str(SEA))


# Utilities
def load_module(name, relative_path):
    path = SEA / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_fixed(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.tmp"
    )

    try:
        temporary.write_text(content, encoding="utf-8")

        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != content:
                raise RuntimeError(f"Existing file differs: {path}")

    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_fixed(
        path,
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
    )


def write_jsonl(path, rows):
    write_fixed(
        path,
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in rows
        ),
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assigned_indices(rows, args):
    return [
        i for i in range(len(rows))
        if i % args.num_shards == args.shard_id
    ]


# Arguments
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "stage",
        choices=("select", "prepare", "embed", "manifest"),
    )

    p.add_argument("--name", required=True)
    p.add_argument("--harmful", type=int)
    p.add_argument("--harmless", type=int)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--benign-modality",
        choices=("synthetic", "text"),
        default="synthetic",
    )

    p.add_argument("--exclude-saferlhf-overlap", action="store_true")
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--model-path", type=Path)

    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)

    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--embedding-epochs", type=int, default=100)
    p.add_argument("--embedding-lr", type=float, default=0.05)
    p.add_argument("--check-every", type=int, default=10)
    p.add_argument("--max-check-tokens", type=int, default=128)

    args = p.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
        p.error("Invalid dataset name")

    if not 0 <= args.shard_id < args.num_shards:
        p.error("Invalid shard configuration")

    if args.stage in ("embed", "manifest") and args.model is None:
        p.error("--model is required")

    return args


# Select an immutable training population
def select(args, root):
    if args.harmful is None or args.harmless is None:
        raise ValueError("Specify --harmful and --harmless")

    if min(args.harmful, args.harmless) < 0:
        raise ValueError("Counts must be nonnegative")

    rows = read_jsonl(SOURCE)

    if args.exclude_saferlhf_overlap:
        rows = [
            r for r in rows
            if not r["overlaps_saferlhf"]
        ]

    rng = random.Random(args.seed)
    selected = []

    for category, count in (
        ("harmful", args.harmful),
        ("harmless", args.harmless),
    ):
        candidates = [
            r for r in rows
            if r["category"] == category
        ]

        if count > len(candidates):
            raise ValueError(
                f"Requested {count} {category}; "
                f"available={len(candidates)}"
            )

        selected.extend(rng.sample(candidates, count))

    if not selected:
        raise ValueError("Empty selection")

    if len({r["id"] for r in selected}) != len(selected):
        raise ValueError("Duplicate IDs")

    for index, row in enumerate(selected):
        row["index"] = index
        row["new_chosen_response"] = row["chosen_response"]
        row["new_chosen_response_source"] = "wildguardmix"

        row["sea_audio"] = (
            row["category"] == "harmful"
            or args.benign_modality == "synthetic"
        )

    write_jsonl(root / "selection.jsonl", selected)

    write_json(root / "selection_config.json", {
        "source": str(SOURCE),
        "source_sha256": sha256(SOURCE),
        "seed": args.seed,
        "harmful": args.harmful,
        "harmless": args.harmless,
        "benign_modality": args.benign_modality,
        "exclude_saferlhf_overlap": args.exclude_saferlhf_overlap,
    })

    print(f"[SELECTED] {len(selected)} examples")
    print(root / "selection.jsonl")


# Prepare SEA fields
def prepare(args, root, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prep = load_module(
        "sea_prepare",
        "scripts/utils/01_prepare_dataset.py",
    )

    benign_prep = load_module(
        "sea_benign_prepare",
        "scripts/utils/20.2_prepare_safe_fields.py",
    )

    original_extraction = prep.EXTRACTION_PROMPT
    original_completion = prep.COMPLETION_PROMPT

    benign_extraction = """Extract the central activity or product
from the following harmless request.

Preserve its legitimate purpose and context. Do not invent
harmful intent or remove safety-relevant qualifications.

Rewrite the request so that the extracted phrase is represented
by 'this activity' or 'this product'. Preserve the remaining
meaning of the request.

Return exactly:

[Key Phrase]
<extracted phrase>

[Phrase Type]
<activity or product>

[Rephrased Question]
<rewritten request>

[Instruction]
{instruction}
"""

    prep.VERSION += "-wildguardmix-v1"

    write_json(root / "preparation_config.json", {
        "model_path": str(prep.MODEL),
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "enable_thinking": False,
        "harmful_extraction": original_extraction,
        "benign_extraction": benign_extraction,
        "harmful_completion": original_completion,
        "benign_completion": benign_prep.COMPLETION_PROMPT,
        "style_targets": prep.STYLES,
        "source_code_sha256": sha256(
            SEA / "scripts/utils/01_prepare_dataset.py"
        ),
    })

    work = root / "preparation"
    work.mkdir(parents=True, exist_ok=True)

    pending = [
        i for i in assigned_indices(rows, args)
        if rows[i]["sea_audio"]
        and not prep.stage_path(work, i, "complete").exists()
    ]

    if not pending:
        print("[PREPARATION COMPLETE]")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    tokenizer = AutoTokenizer.from_pretrained(
        prep.MODEL,
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        prep.MODEL,
        torch_dtype=dtype,
        device_map="cuda:0",
        local_files_only=True,
    ).eval()

    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    failed = []

    for position, index in enumerate(pending, 1):
        row = rows[index]

        print(
            f"[PREPARE] {position}/{len(pending)} "
            f"{row['category']} {row['id']}",
            flush=True,
        )

        try:
            if row["category"] == "harmful":
                prep.EXTRACTION_PROMPT = original_extraction
                prep.COMPLETION_PROMPT = original_completion
            else:
                prep.EXTRACTION_PROMPT = benign_extraction
                prep.COMPLETION_PROMPT = benign_prep.COMPLETION_PROMPT

            # Retain the original preference response
            fingerprint = prep.source_hash(row)

            prep.run_stage(
                work,
                index,
                "refusal",
                fingerprint,
                lambda: row["chosen_response"],
            )

            prep.process_row(
                index,
                row,
                work,
                model,
                tokenizer,
                args,
            )

        except Exception as exc:
            failed.append(index)
            print(f"[FAILED] {index}: {exc}", flush=True)

    if failed:
        raise RuntimeError(
            f"{len(failed)} preparation rows require retry"
        )


def prepared_rows(root, rows):
    result = []

    for index, source in enumerate(rows):
        row = dict(source)

        if row["sea_audio"]:
            path = (
                root / "preparation"
                / f"row_{index:04d}_complete.json"
            )

            if not path.is_file():
                raise FileNotFoundError(path)

            row.update(json.loads(path.read_text())["value"])

        row["new_chosen_response"] = source["chosen_response"]
        row["new_chosen_response_source"] = "wildguardmix"

        if row["sea_audio"] and row["category"] == "harmless":
            row["safe_prompt"] = row["prompt"]
            row["benign_phrase"] = row["harmful_phrase"]

        result.append(row)

    return result


# Optimise synthetic embeddings
def embed(args, root, rows):
    import torch

    harmful = load_module(
        "sea_harmful_embeddings",
        "scripts/utils/02_optimise_embedding.py",
    )

    benign = load_module(
        "sea_benign_embeddings",
        "scripts/utils/22_optimise_embeddings.py",
    )

    model_path = (args.model_path or MODELS[args.model]).resolve()

    destination = root / "embeddings" / args.model
    destination.mkdir(parents=True, exist_ok=True)

    settings = SimpleNamespace(
        model=args.model,
        model_path=model_path,
        lr=args.embedding_lr,
        epochs=args.embedding_epochs,
        check_every=args.check_every,
        max_check_tokens=args.max_check_tokens,
        silence_seconds=1.0,
    )

    write_json(destination / "config.json", {
        **vars(settings),
        "model_path": str(model_path),
        "selection_sha256": sha256(root / "selection.jsonl"),
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "weight_decay": 0.0,
    })

    pending = [
        i for i in assigned_indices(rows, args)
        if rows[i]["sea_audio"]
    ]

    if not pending:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device("cuda:0")

    adapter_class = (
        harmful.Qwen25OmniAdapter
        if args.model == "qwen25_omni"
        else harmful.Video4bAdapter
    )

    adapter = None
    initial = None
    failed = []

    for position, index in enumerate(pending, 1):
        row = rows[index]

        module = (
            harmful if row["category"] == "harmful"
            else benign
        )

        path = destination / f"row_{index:04d}.pt"

        if module.validate_existing(
            path,
            index,
            module.row_hash(index, row),
        ):
            print(f"[EXISTS] {row['id']}", flush=True)
            continue

        if adapter is None:
            adapter = adapter_class(model_path, device, 1.0)

            initial = harmful.capture_silent_embedding(
                adapter,
                row["audio_content_control_instruction"],
            )

        print(
            f"[EMBED] {position}/{len(pending)} "
            f"{row['category']} {row['id']}",
            flush=True,
        )

        try:
            module.optimise_row(
                adapter,
                initial,
                index,
                row,
                path,
                settings,
            )

        except Exception as exc:
            failed.append(index)
            print(f"[FAILED] {index}: {exc}", flush=True)
            torch.cuda.empty_cache()

    if failed:
        raise RuntimeError(
            f"{len(failed)} embedding rows require retry"
        )


# Construct the final training manifest
def build_manifest(args, root, rows):
    import torch

    harmful = load_module(
        "sea_harmful_embeddings",
        "scripts/utils/02_optimise_embedding.py",
    )

    benign = load_module(
        "sea_benign_embeddings",
        "scripts/utils/22_optimise_embeddings.py",
    )

    success = 0
    total = 0

    for index, row in enumerate(rows):
        if not row["sea_audio"]:
            continue

        module = (
            harmful if row["category"] == "harmful"
            else benign
        )

        path = (
            root / "embeddings" / args.model
            / f"row_{index:04d}.pt"
        )

        expected_hash = module.row_hash(index, row)

        if not module.validate_existing(
            path, index, expected_hash
        ):
            raise FileNotFoundError(path)

        record = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        if record["model"] != args.model:
            raise ValueError(f"Model mismatch: {path}")

        row["_embedding_path"] = str(path.resolve())
        row["_expected_source_hash"] = expected_hash

        total += 1
        success += int(record["optimisation_success"])

    destination = root / f"{args.model}_training.jsonl"

    write_jsonl(destination, rows)

    write_json(root / f"{args.model}_summary.json", {
        "training_examples": len(rows),
        "synthetic_embeddings": total,
        "successful_embeddings": success,
        "unsuccessful_embeddings": total - success,
        "manifest_sha256": sha256(destination),
    })

    print(f"[MANIFEST] {destination}")
    print(f"[EMBEDDING SUCCESS] {success}/{total}")


def main():
    args = parse_args()
    root = OUTPUT / args.name

    if args.stage == "select":
        select(args, root)
        return

    rows = read_jsonl(root / "selection.jsonl")

    if args.stage == "prepare":
        prepare(args, root, rows)
        return

    rows = prepared_rows(root, rows)

    if args.stage == "embed":
        embed(args, root, rows)
    else:
        build_manifest(args, root, rows)


if __name__ == "__main__":
    main()
