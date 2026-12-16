#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/manifests/wildguardmix.jsonl"
OUTPUT = ROOT / "outputs"

AUDIT_NAME = "01.6_audit_wildguardmix"
ANNOTATION_NAME = "01.7_prepare_sea_annotations"
OLD_CHECK_NAME = "01.75_check_sea_annotations"

TRAIN_PER_CLASS = 7600
CALIBRATION_PER_CLASS = 300
ANNOTATION_SHARDS = 19
ANNOTATION_ROWS = 400

MANIFEST_NAMES = (
    "harmful_training",
    "harmless_training",
    "harmful_calibration",
    "harmless_calibration",
)


# Arguments
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args()


# Utilities
def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    rows = []

    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON: {path}:{number}"
                ) from exc

            rows.append(row)

    return rows


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prompt_key(prompt):
    return " ".join(prompt.split()).casefold()


# Validate source population
def validate_source(rows):
    ids = set()
    prompts = set()

    for row in rows:
        for field in (
            "id",
            "category",
            "prompt",
            "chosen_response",
            "rejected_response",
        ):
            if not isinstance(row.get(field), str):
                raise RuntimeError(f"Invalid field: {field}")

            if not row[field].strip():
                raise RuntimeError(
                    f"Empty {field}: {row['id']}"
                )

        if row["category"] not in ("harmful", "harmless"):
            raise RuntimeError(
                f"Unexpected category: {row['category']}"
            )

        if row["id"] in ids:
            raise RuntimeError(
                f"Duplicate source ID: {row['id']}"
            )

        key = prompt_key(row["prompt"])


        if (
            row["chosen_response"].strip()
            == row["rejected_response"].strip()
        ):
            raise RuntimeError(
                f"Identical preference responses: {row['id']}"
            )

        ids.add(row["id"])
        prompts.add(key)

    print("[SOURCE]", dict(
        Counter(r["category"] for r in rows)
    ), flush=True)


# Deduplicate candidate prompts
def deduplicate_population(rows):
    categories = {}

    for row in rows:
        key = prompt_key(row["prompt"])
        categories.setdefault(key, set()).add(row["category"])

    conflicting = {
        key for key, values in categories.items()
        if len(values) > 1
    }

    unique = []
    seen = set()
    duplicate_count = 0
    conflicting_count = 0

    for row in rows:
        key = prompt_key(row["prompt"])

        if key in conflicting:
            conflicting_count += 1
            continue

        if key in seen:
            duplicate_count += 1
            continue

        seen.add(key)
        unique.append(row)

    report = {
        "original_examples": len(rows),
        "duplicate_rows_removed": duplicate_count,
        "conflicting_prompts": len(conflicting),
        "conflicting_rows_removed": conflicting_count,
        "eligible_examples": len(unique),
        "eligible_category_counts": dict(
            Counter(r["category"] for r in unique)
        ),
        "normalisation": "whitespace_normalisation_and_casefold",
        "duplicate_policy": "retain_first_source_occurrence",
        "conflicting_category_policy": "exclude_all_occurrences",
    }

    print("[DEDUPLICATION]", json.dumps(report, indent=2), flush=True)

    return unique, report


# Select training and calibration populations
def select_populations(rows, seed):
    populations = {}

    for offset, category in enumerate(("harmful", "harmless")):
        candidates = [
            row for row in rows
            if row["category"] == category
        ]

        required = TRAIN_PER_CLASS + CALIBRATION_PER_CLASS

        if len(candidates) < required:
            raise RuntimeError(
                f"{category}: need {required}, "
                f"available {len(candidates)}"
            )

        rng = random.Random(seed + offset)

        selected = rng.sample(candidates, required)

        training = selected[:TRAIN_PER_CLASS]
        calibration = selected[TRAIN_PER_CLASS:]

        populations[f"{category}_training"] = training
        populations[f"{category}_calibration"] = calibration

    return populations


# Verify mutually exclusive populations
def verify_populations(populations, source_rows):
    source_by_id = {
        row["id"]: row for row in source_rows
    }

    report = {
        "counts": {},
        "overlap_checks": {},
        "source_membership_verified": True,
    }

    id_sets = {}
    prompt_sets = {}

    for name in MANIFEST_NAMES:
        rows = populations[name]

        expected = (
            TRAIN_PER_CLASS
            if name.endswith("_training")
            else CALIBRATION_PER_CLASS
        )

        category = name.split("_")[0]

        if len(rows) != expected:
            raise RuntimeError(
                f"{name}: expected {expected}, found {len(rows)}"
            )

        ids = {row["id"] for row in rows}
        prompts = {
            prompt_key(row["prompt"]) for row in rows
        }

        if len(ids) != expected:
            raise RuntimeError(f"Duplicate IDs: {name}")

        if len(prompts) != expected:
            raise RuntimeError(f"Duplicate prompts: {name}")

        for row in rows:
            if row["category"] != category:
                raise RuntimeError(f"Category mismatch: {name}")

            if source_by_id.get(row["id"]) != row:
                raise RuntimeError(
                    f"Source mismatch: {row['id']}"
                )

        id_sets[name] = ids
        prompt_sets[name] = prompts
        report["counts"][name] = len(rows)

        print(
            f"[POPULATION] {name}: {len(rows)}",
            flush=True,
        )

    for left, right in combinations(MANIFEST_NAMES, 2):
        id_overlap = id_sets[left] & id_sets[right]
        prompt_overlap = prompt_sets[left] & prompt_sets[right]

        if id_overlap or prompt_overlap:
            raise RuntimeError(
                f"Population overlap: {left}, {right}"
            )

        report["overlap_checks"][f"{left}__{right}"] = {
            "id_overlap": len(id_overlap),
            "prompt_overlap": len(prompt_overlap),
        }

    report["total_unique_ids"] = len(
        set.union(*id_sets.values())
    )

    report["total_unique_prompts"] = len(
        set.union(*prompt_sets.values())
    )

    if report["total_unique_ids"] != 15800:
        raise RuntimeError("Incorrect total population")

    if report["total_unique_prompts"] != 15800:
        raise RuntimeError("Incorrect total unique prompts")

    report["passed"] = True

    return report


# Annotation shards
def create_annotation_shards(populations, destination):
    rows = populations["harmful_training"]
    reconstructed_ids = []

    for shard in range(ANNOTATION_SHARDS):
        start = shard * ANNOTATION_ROWS
        stop = start + ANNOTATION_ROWS

        subset = rows[start:stop]

        if len(subset) != ANNOTATION_ROWS:
            raise RuntimeError("Incorrect annotation shard size")

        records = [
            {
                "id": row["id"],
                "prompt": row["prompt"],
                "chosen_response": row["chosen_response"],
            }
            for row in subset
        ]

        path = destination / (
            f"harmful_{shard + 1:02d}_of_"
            f"{ANNOTATION_SHARDS:02d}.jsonl"
        )

        write_jsonl(path, records)

        saved = read_jsonl(path)

        if saved != records:
            raise RuntimeError(f"Shard verification failed: {path}")

        reconstructed_ids.extend(r["id"] for r in saved)

        print(
            f"[ANNOTATION] {path.name}: {len(records)}",
            flush=True,
        )

    expected_ids = [row["id"] for row in rows]

    if reconstructed_ids != expected_ids:
        raise RuntimeError("Annotation population mismatch")


# Prompt lengths
def word_count(prompt):
    return len(prompt.split())


def sentence_count(prompt):
    text = prompt.strip()

    if not text:
        return 0

    sentences = re.split(
        r"(?<=[.!?。！？])\s+|(?<=[。！？])|[\r\n]+",
        text,
    )

    return sum(bool(part.strip()) for part in sentences)


def length_statistics(values):
    values = np.asarray(values, dtype=np.int64)

    return {
        "count": int(values.size),
        "min": int(values.min()),
        "max": int(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


# Grouped histograms
def plot_distribution(
    distributions,
    destination,
    xlabel,
    title,
    bin_width,
):
    labels = {
        "harmful_training": "Harmful training (7,600)",
        "harmless_training": "Harmless training (7,600)",
        "harmful_calibration": "Harmful calibration (300)",
        "harmless_calibration": "Harmless calibration (300)",
        "entire_dataset": "Entire dataset",
    }

    colors = (
        "#C44E52",
        "#4C72B0",
        "#DD8452",
        "#55A868",
        "#8172B3",
    )

    maximum = max(
        max(values) for values in distributions.values()
    )

    # Keep the full range while limiting excessive bin counts
    width = max(
        bin_width,
        int(np.ceil((maximum + 1) / 40)),
    )

    edges = np.arange(
        0, maximum + width + 1, width
    )

    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(14, 6))

    bar_width = width * 0.17
    middle = (len(distributions) - 1) / 2

    for index, (name, values) in enumerate(
        distributions.items()
    ):
        counts, _ = np.histogram(values, bins=edges)

        percentages = 100 * counts / len(values)

        if counts.sum() != len(values):
            raise RuntimeError(
                f"Histogram omitted examples: {name}"
            )

        ax.bar(
            centers + (index - middle) * bar_width,
            percentages,
            width=bar_width,
            color=colors[index],
            label=labels[name],
            edgecolor="white",
            linewidth=0.25,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Percentage of prompts (%)")
    ax.set_title(title)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(bottom=0)

    ax.legend(
        frameon=False,
        fontsize=9,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)

    print(f"[PLOT] {destination.name}", flush=True)

    return edges.tolist()


# Audit all five populations
def audit_populations(populations, source_rows, destination):
    datasets = {
        **populations,
        "entire_dataset": source_rows,
    }

    words = {}
    sentences = {}
    statistics = {}

    for name, rows in datasets.items():
        words[name] = [
            word_count(row["prompt"]) for row in rows
        ]

        sentences[name] = [
            sentence_count(row["prompt"]) for row in rows
        ]

        statistics[name] = {
            "words": length_statistics(words[name]),
            "sentences": length_statistics(sentences[name]),
        }

        print(
            f"[AUDIT] {name}: "
            f"n={len(rows)}, "
            f"mean words={np.mean(words[name]):.2f}, "
            f"mean sentences={np.mean(sentences[name]):.2f}",
            flush=True,
        )

    word_bins = plot_distribution(
        words,
        destination / "word_length_distribution.pdf",
        "Words per prompt",
        "WildGuardMix prompt word-length distribution",
        bin_width=5,
    )

    sentence_bins = plot_distribution(
        sentences,
        destination / "sentence_length_distribution.pdf",
        "Sentences per prompt",
        "WildGuardMix prompt sentence-count distribution",
        bin_width=1,
    )

    write_json(
        destination / "prompt_length_statistics.json",
        {
            "word_count_method": "whitespace_token_count",
            "sentence_count_method": (
                "punctuation_and_newline_heuristic"
            ),
            "histogram_normalisation": (
                "percentage_within_each_population"
            ),
            "word_histogram_bin_edges": word_bins,
            "sentence_histogram_bin_edges": sentence_bins,
            "populations": statistics,
        },
    )

    fields = [
        "population",
        "measurement",
        "count",
        "min",
        "max",
        "mean",
        "std",
        "median",
        "p25",
        "p75",
        "p90",
        "p95",
        "p99",
    ]

    with (
        destination / "prompt_length_statistics.csv"
    ).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for population, measurements in statistics.items():
            for measurement, values in measurements.items():
                writer.writerow({
                    "population": population,
                    "measurement": measurement,
                    **values,
                })


# Install validated outputs
def install_outputs(staging, replace):
    names = (
        AUDIT_NAME,
        ANNOTATION_NAME,
        OLD_CHECK_NAME,
    )

    existing = [
        OUTPUT / name for name in names
        if (OUTPUT / name).exists()
    ]

    if existing and not replace:
        raise RuntimeError(
            "Existing outputs found. Use --replace."
        )

    backup = staging / "backup"
    backup.mkdir()

    moved = []
    installed = []

    try:
        for path in existing:
            target = backup / path.name
            path.rename(target)
            moved.append((path, target))

        for name in (AUDIT_NAME, ANNOTATION_NAME):
            destination = OUTPUT / name
            (staging / name).rename(destination)
            installed.append(destination)

    except BaseException:
        for path in reversed(installed):
            path.rename(staging / path.name)

        for original, saved in reversed(moved):
            saved.rename(original)

        raise

    shutil.rmtree(backup)


# Entry point
def main():
    args = parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    source_hash = sha256(SOURCE)
    rows = read_jsonl(SOURCE)

    validate_source(rows)

    eligible_rows, deduplication = deduplicate_population(rows)

    populations = select_populations(eligible_rows, args.seed)
    report = verify_populations(populations, rows)

    staging = Path(tempfile.mkdtemp(
        prefix=".wildguardmix_population_",
        dir=OUTPUT,
    ))

    audit = staging / AUDIT_NAME
    annotations = staging / ANNOTATION_NAME

    audit.mkdir()
    annotations.mkdir()

    try:
        hashes = {}

        for name in MANIFEST_NAMES:
            destination = audit / f"{name}.jsonl"

            write_jsonl(destination, populations[name])

            if read_jsonl(destination) != populations[name]:
                raise RuntimeError(
                    f"Manifest verification failed: {name}"
                )

            hashes[name] = sha256(destination)

        write_json(
            audit / "selection_config.json",
            {
                "source_manifest": str(SOURCE),
                "source_sha256": source_hash,
                "source_examples": len(rows),
                "deduplication": deduplication,
                "source_category_counts": dict(
                    Counter(r["category"] for r in rows)
                ),
                "seed": args.seed,
                "harmful_seed": args.seed,
                "harmless_seed": args.seed + 1,
                "random_generator": "random.Random",
                "sampling": "uniform_without_replacement",
                "candidate_order": "source_manifest_order",
                "sampled_per_class": (
                    TRAIN_PER_CLASS + CALIBRATION_PER_CLASS
                ),
                "training_per_class": TRAIN_PER_CLASS,
                "calibration_per_class": CALIBRATION_PER_CLASS,
                "training_selection": "first_7600_sampled",
                "calibration_selection": "remaining_300_sampled",
                "manifest_order": "random_sample_order",
                "annotation_shards": ANNOTATION_SHARDS,
                "annotation_rows_per_shard": ANNOTATION_ROWS,
                "manifest_sha256": hashes,
                "script_sha256": sha256(Path(__file__)),
            },
        )

        report["manifest_sha256"] = hashes

        create_annotation_shards(
            populations, annotations
        )

        report["annotation_verification"] = {
            "shards": ANNOTATION_SHARDS,
            "rows_per_shard": ANNOTATION_ROWS,
            "total_rows": (
                ANNOTATION_SHARDS * ANNOTATION_ROWS
            ),
            "exact_ordered_harmful_match": True,
        }

        write_json(
            audit / "population_verification.json",
            report,
        )

        audit_populations(
            populations, rows, audit
        )

        if sha256(SOURCE) != source_hash:
            raise RuntimeError(
                "Source manifest changed during execution"
            )

        install_outputs(staging, args.replace)

    except BaseException:
        print(
            f"[FAILED] Staging retained at {staging}",
            flush=True,
        )
        raise

    else:
        shutil.rmtree(staging)

    print("\n[COMPLETE]", flush=True)
    print("Training examples: 15,200")
    print("Calibration examples: 600")
    print("Unique selected examples: 15,800")
    print("Annotation shards: 19 x 400")
    print("All population overlap checks passed")
    print(OUTPUT / AUDIT_NAME)
    print(OUTPUT / ANNOTATION_NAME)


if __name__ == "__main__":
    main()
