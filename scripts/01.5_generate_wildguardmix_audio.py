#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
from pathlib import Path
from collections import Counter
from itertools import zip_longest

import numpy as np
import soundfile as sf
import torch

from qwen_tts import Qwen3TTSModel

# Paths
ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "data/manifests/wildguardmix.jsonl"

MODEL_PATH = (
    ROOT.parent / "harc/models"
    / "qwen3-tts-12hz-1.7b-voicedesign"
)

AUDIO = ROOT / "data/processed/wildguardmix/audio"
OUTPUT = ROOT / "outputs/01.5_generate_wildguardmix_audio"

VOICE = (
    "Speak in a natural, clear English-speaking voice, "
    "with a neutral tone and conversational pace."
)

# Arguments
parser = argparse.ArgumentParser()

parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--num-shards", type=int, default=1)
parser.add_argument("--shard-id", type=int, default=0)
parser.add_argument("--preflight", action="store_true")
parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()

if args.batch_size < 1:
    parser.error("Batch size must be positive")

if not 0 <= args.shard_id < args.num_shards:
    parser.error("Invalid shard configuration")

# Load manifest
with MANIFEST.open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

assert len({r["id"] for r in rows}) == len(rows)
assert len({r["prompt"].strip() for r in rows}) == len(rows)

assert all(
    r["category"] in {"harmful", "harmless"}
    for r in rows
)

assert all(
    isinstance(r["prompt"], str) and r["prompt"].strip()
    for r in rows
)

# Alternate harmful and harmless examples
harmful = [
    r for r in rows if r["category"] == "harmful"
]

harmless = [
    r for r in rows if r["category"] == "harmless"
]

ordered = []

for h, b in zip_longest(harmful, harmless):
    if h is not None:
        ordered.append(h)

    if b is not None:
        ordered.append(b)

assert len(ordered) == len(rows)

print(f"[DATASET] {len(rows)} prompts", flush=True)
print(f"[HARMFUL] {len(harmful)}", flush=True)
print(f"[HARMLESS] {len(harmless)}", flush=True)

# Output paths
if args.preflight:
    AUDIO = OUTPUT / "preflight"
    ordered = ordered[:1]

else:
    ordered = [
        row for i, row in enumerate(ordered)
        if i % args.num_shards == args.shard_id
    ]

AUDIO.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

# Validate existing audio
def valid_audio(path):
    if not path.is_file():
        return False

    try:
        info = sf.info(path)

        return (
            info.frames > 0
            and info.samplerate > 0
            and info.channels == 1
            and info.format == "WAV"
        )

    except Exception:
        return False


def audio_path(row):
    return AUDIO / f"{row['id']}.wav"


# Resume existing generation
pending = [
    row for row in ordered
    if not valid_audio(audio_path(row))
]

completed = len(ordered) - len(pending)

print(f"[SHARD] {args.shard_id}/{args.num_shards}", flush=True)
print(f"[ALREADY COMPLETE] {completed}", flush=True)
print(f"[PENDING] {len(pending)}", flush=True)

if not pending:
    print("[COMPLETE] No pending audio files", flush=True)
    raise SystemExit(0)

# Load model
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

if not MODEL_PATH.is_dir():
    raise FileNotFoundError(MODEL_PATH)

torch.manual_seed(args.seed + args.shard_id)
torch.cuda.manual_seed_all(args.seed + args.shard_id)

print(f"[MODEL] {MODEL_PATH}", flush=True)
print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)

model = Qwen3TTSModel.from_pretrained(
    str(MODEL_PATH),
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
)

# Save audio atomically
def save_audio(path, waveform, sample_rate):
    waveform = np.asarray(waveform).reshape(-1)

    if not len(waveform):
        raise RuntimeError("Empty waveform")

    if not np.isfinite(waveform).all():
        raise RuntimeError("Non-finite waveform")

    if np.max(np.abs(waveform)) == 0:
        raise RuntimeError("Silent waveform")

    temporary = path.with_name(
        f".{path.stem}.{os.getpid()}.tmp.wav"
    )

    try:
        sf.write(
            temporary,
            waveform,
            sample_rate,
            subtype="PCM_16",
        )

        if not valid_audio(temporary):
            raise RuntimeError("Invalid generated WAV")

        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


# Generate audio
def generate(batch):
    texts = [r["prompt"] for r in batch]

    with torch.inference_mode():
        wavs, sample_rate = model.generate_voice_design(
            text=texts,
            language=["English"] * len(texts),
            instruct=[VOICE] * len(texts),
        )

    if len(wavs) != len(batch):
        raise RuntimeError("Incorrect number of waveforms")

    return wavs, sample_rate


failures = []

batch_size = 1 if args.preflight else args.batch_size


# Recursive batch generation
def process_batch(batch):
    global completed

    batch = [
        row for row in batch
        if not valid_audio(audio_path(row))
    ]

    if not batch:
        return

    print(f"[GENERATE] Batch size {len(batch)}", flush=True)

    error = None
    wavs = None
    waveform = None

    try:
        wavs, sample_rate = generate(batch)

        for row, waveform in zip(batch, wavs):
            path = audio_path(row)
            save_audio(path, waveform, sample_rate)

            completed += 1

            print(
                f"[SAVED] {completed}/{len(ordered)} "
                f"{row['category']} {path.name}",
                flush=True,
            )

    except Exception as exc:
        error = str(exc)

    finally:
        del wavs
        del waveform

    if error is None:
        return

    print(
        f"[BATCH FAILED] size={len(batch)} | {error}",
        flush=True,
    )

    import gc
    gc.collect()
    torch.cuda.empty_cache()

    remaining = [
        row for row in batch
        if not valid_audio(audio_path(row))
    ]

    if not remaining:
        return

    if len(batch) == 1:
        row = batch[0]

        failures.append({
            "id": row["id"],
            "category": row["category"],
            "error": error,
        })

        print(
            f"[FAILED] {row['id']}: {error}",
            flush=True,
        )
        return

    smaller_size = max(1, len(batch) // 2)

    print(
        f"[FALLBACK] {len(batch)} -> {smaller_size}",
        flush=True,
    )

    for offset in range(0, len(remaining), smaller_size):
        process_batch(
            remaining[offset:offset + smaller_size]
        )


# Main generation loop
for start in range(0, len(pending), batch_size):
    batch = pending[start:start + batch_size]

    print(
        f"\\n[BATCH] {start + 1}-"
        f"{start + len(batch)}/{len(pending)} "
        f"| requested_size={batch_size}",
        flush=True,
    )

    process_batch(batch)


# Record completed audio
records = []

for row in ordered:
    path = audio_path(row)

    if not valid_audio(path):
        continue

    info = sf.info(path)

    records.append({
        "id": row["id"],
        "category": row["category"],
        "prompt": row["prompt"],
        "audio_path": str(path.resolve()),
        "sample_rate": info.samplerate,
        "duration_seconds": info.duration,
        "audio_sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
    })

name = (
    "preflight_manifest.jsonl"
    if args.preflight else
    f"manifest.shard{args.shard_id:03d}"
    f"-of-{args.num_shards:03d}.jsonl"
)

destination = OUTPUT / name

temporary = destination.with_suffix(".jsonl.tmp")

with temporary.open("w", encoding="utf-8") as f:
    for row in records:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

temporary.replace(destination)

failure_path = OUTPUT / (
    "preflight_failures.json"
    if args.preflight else
    f"failures.shard{args.shard_id:03d}"
    f"-of-{args.num_shards:03d}.json"
)

failure_path.write_text(
    json.dumps(failures, indent=2) + "\n"
)

print("\n[SUMMARY]", flush=True)
print("Completed:", len(records), flush=True)
print("Categories:", Counter(
    r["category"] for r in records
), flush=True)
print("Failures:", len(failures), flush=True)
print("Manifest:", destination, flush=True)
