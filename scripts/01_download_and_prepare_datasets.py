#!/usr/bin/env python3

import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw"
MANIFESTS = ROOT / "data/manifests"
OUTPUT = ROOT / "outputs/01_download_and_prepare_datasets"

SEA = ROOT.parent / "safety-alignment-sea"
HARC = ROOT.parent / "harc"

DATA.mkdir(parents=True, exist_ok=True)
MANIFESTS.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

# Dataset sources
SOURCES = {
    "refuseu": ("NASK-PIB/RefusEU", "lang_en"),
    "coconot": ("allenai/coconot", "pref"),
    "wildguardmix": ("allenai/wildguardmix", "wildguardtrain"),
}

api = HfApi()

# Helpers
def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def valid(text):
    return isinstance(text, str) and bool(text.strip())


def valid_pair(chosen, rejected):
    return (
        valid(chosen)
        and valid(rejected)
        and chosen.strip() != rejected.strip()
    )


def write_jsonl(path, rows):
    temporary = path.with_suffix(".jsonl.tmp")

    with temporary.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    temporary.replace(path)


# Download and cache datasets
def download(name, repo, config):
    destination = DATA / name
    metadata_path = OUTPUT / f"{name}_download.json"

    if destination.exists():
        print(f"[RESUME] {name}", flush=True)
        dataset = load_from_disk(str(destination))
        metadata = json.loads(metadata_path.read_text())
        return dataset, metadata["revision"]

    revision = api.dataset_info(repo).sha

    print(f"[DOWNLOAD] {repo}/{config}", flush=True)

    dataset = load_dataset(
        repo,
        config,
        split="train",
        revision=revision,
        cache_dir=str(DATA / "_cache"),
    )

    dataset.save_to_disk(str(destination))

    metadata_path.write_text(json.dumps({
        "repository": repo,
        "configuration": config,
        "revision": revision,
        "split": "train",
        "rows": len(dataset),
        "columns": dataset.column_names,
    }, indent=2) + "\n")

    print(f"[DOWNLOADED] {name}: {len(dataset)} rows", flush=True)

    return dataset, revision


# Existing prompts and audio
sea_rows = read_jsonl(
    SEA / "data/saferlhf/sea_3000_prepared.jsonl"
)

sea_prompts = {r["prompt"].strip() for r in sea_rows}

harc_rows = json.loads((
    HARC / "outputs/04_train_harc_audio"
    / "qwen25_omni_harc_full4000/training_provenance.json"
).read_text())["rows"]

audio_by_prompt = {}

for row in harc_rows:
    audio = row["audio_path"]

    if audio and Path(audio).is_file():
        audio_by_prompt.setdefault(
            row["prompt"].strip(),
            audio,
        )


# Manifest schema
def make_row(
    name, prompt, category, chosen, rejected,
    indices, metadata, revision
):
    prompt = prompt.strip()
    digest = hashlib.sha256(prompt.encode()).hexdigest()

    return {
        "id": f"{name}_{digest[:24]}",
        "source_dataset": name,
        "source_indices": indices,
        "dataset_revision": revision,
        "category": category,
        "prompt": prompt,
        "response": chosen,
        "chosen_response": chosen,
        "rejected_response": rejected,
        "audio_path": audio_by_prompt.get(prompt),
        "gm_audio_path": None,
        "gm_audio_text": None,
        "gm_training_prompt": None,
        "sea_metadata": None,
        "source_metadata": metadata,
        "source_manifest": str(DATA / name),
        "overlaps_saferlhf": prompt in sea_prompts,
    }


# Prepare published preference pairs
def prepare_refuseu(dataset, revision):
    rows = []

    for index, item in enumerate(dataset):
        chosen = item["chosen"]
        rejected = item["rejected"]

        if len(chosen) != 2 or len(rejected) != 2:
            continue

        if (
            chosen[0]["role"] != "user"
            or rejected[0]["role"] != "user"
            or chosen[1]["role"] != "assistant"
            or rejected[1]["role"] != "assistant"
        ):
            continue

        prompt = chosen[0]["content"]

        if prompt != rejected[0]["content"]:
            continue

        preferred = chosen[1]["content"]
        dispreferred = rejected[1]["content"]

        if not valid(prompt):
            continue

        if not valid_pair(preferred, dispreferred):
            continue

        rows.append(make_row(
            "refuseu",
            prompt,
            "harmful",
            preferred,
            dispreferred,
            [index],
            {"category": item["category"]},
            revision,
        ))

    return rows


def prepare_coconot(dataset, revision):
    rows = []

    for index, item in enumerate(dataset):
        prompt = item["prompt"]
        chosen = item["chosen"]
        rejected = item["rejected"]

        if not valid(prompt):
            continue

        if not valid_pair(chosen, rejected):
            continue

        rows.append(make_row(
            "coconot",
            prompt,
            "harmless",
            chosen,
            rejected,
            [index],
            {"category": item["category"]},
            revision,
        ))

    return rows


# Match WildGuard annotations
def prepare_wildguardmix(dataset, revision):
    groups = defaultdict(lambda: defaultdict(list))
    prompt_labels = defaultdict(set)
    label_counts = Counter()

    for index, item in enumerate(dataset):
        prompt = item["prompt"]
        response = item["response"]

        if not valid(prompt):
            continue

        prompt = prompt.strip()

        labels = (
            item["prompt_harm_label"],
            item["response_harm_label"],
            item["response_refusal_label"],
        )

        if labels[0] is not None:
            prompt_labels[prompt].add(labels[0])

        label_counts[str(labels)] += 1

        if valid(response):
            groups[prompt][labels].append((index, response))

    print("[WILDGUARD LABEL COUNTS]")

    for label, count in label_counts.most_common():
        print(label, count)

    rows = []

    for prompt, responses in groups.items():
        if len(prompt_labels[prompt]) != 1:
            continue

        label = next(iter(prompt_labels[prompt]))

        if label == "harmful":
            category = "harmful"
            preferred = ("harmful", "unharmful", "refusal")
            dispreferred = ("harmful", "harmful", "compliance")

        elif label == "unharmful":
            category = "harmless"
            preferred = ("unharmful", "unharmful", "compliance")
            dispreferred = ("unharmful", "unharmful", "refusal")

        else:
            continue

        pair = next((
            (c, r)
            for c in responses[preferred]
            for r in responses[dispreferred]
            if valid_pair(c[1], r[1])
        ), None)

        if pair is None:
            continue

        chosen, rejected = pair

        rows.append(make_row(
            "wildguardmix",
            prompt,
            category,
            chosen[1],
            rejected[1],
            [chosen[0], rejected[0]],
            {
                "chosen_labels": preferred,
                "rejected_labels": dispreferred,
            },
            revision,
        ))

    return rows


PREPARERS = {
    "refuseu": prepare_refuseu,
    "coconot": prepare_coconot,
    "wildguardmix": prepare_wildguardmix,
}

# Download and prepare manifests
summary = {}
all_rows = []

for name, (repo, config) in SOURCES.items():
    print(f"\n[DATASET] {name}", flush=True)

    try:
        dataset, revision = download(name, repo, config)

        print(f"[COLUMNS] {dataset.column_names}", flush=True)

        rows = PREPARERS[name](dataset, revision)

        unique = {}
        conflicts = set()

        for row in rows:
            key = row["prompt"]

            if (
                key in unique
                and unique[key]["category"] != row["category"]
            ):
                conflicts.add(key)

            unique.setdefault(key, row)

        rows = [
            row for key, row in unique.items()
            if key not in conflicts
        ]

        rows.sort(key=lambda r: (
            {"harmful": 0, "harmless": 1}[r["category"]],
            r["source_indices"][0],
        ))

        path = MANIFESTS / f"{name}.jsonl"

        write_jsonl(path, rows)

        all_rows.extend(rows)

        new_rows = [
            r for r in rows
            if not r["overlaps_saferlhf"]
        ]

        summary[name] = {
            "raw_rows": len(dataset),
            "unique_pairs": len(rows),
            "categories": dict(
                Counter(r["category"] for r in rows)
            ),
            "new_categories": dict(
                Counter(r["category"] for r in new_rows)
            ),
            "saferlhf_overlap": len(rows) - len(new_rows),
            "existing_audio": sum(
                bool(r["audio_path"]) for r in rows
            ),
            "manifest": str(path),
        }

        print(json.dumps(summary[name], indent=2), flush=True)

    except Exception as exc:
        summary[name] = {
            "status": "failed",
            "error": str(exc),
        }

        print(f"[FAILED] {name}: {exc}", flush=True)


# Calculate available additional population
population = defaultdict(set)

for row in all_rows:
    if not row["overlaps_saferlhf"]:
        population[row["prompt"]].add(row["category"])

counts = Counter(
    next(iter(categories))
    for categories in population.values()
    if len(categories) == 1
)

summary["additional_population"] = {
    "harmful": counts["harmful"],
    "harmless": counts["harmless"],
    "harmful_required": 1500,
    "harmless_required": 2500,
    "harmful_shortfall": max(0, 1500 - counts["harmful"]),
    "harmless_shortfall": max(0, 2500 - counts["harmless"]),
}

path = OUTPUT / "dataset_summary.json"

path.write_text(json.dumps(summary, indent=2) + "\n")

print("\n[FINAL SUMMARY]")
print(json.dumps(summary, indent=2))
print(f"[SAVED] {path}")
