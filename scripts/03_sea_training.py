#!/usr/bin/env python3

import argparse
import fcntl
import hashlib
from contextlib import contextmanager
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from peft.tuners.tuners_utils import BaseTunerLayer
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[1]
SEA = ROOT.parent / "safety-alignment-sea"
sys.path.insert(0, str(SEA))

import copy
from types import SimpleNamespace

import eval_audio_jailbreaks as shared

evaluation = shared.evaluation

from scripts.training.adapters import load_adapter
from scripts.training.lora import apply_lora
from scripts.training.checkpoints import save_weights

POPULATION = ROOT / "outputs/01.6_audit_wildguardmix"
AUDIO = ROOT / "data/processed/wildguardmix/audio"

MODELS = {
    "qwen25_omni": ROOT / "models/qwen2.5-omni-7b",
    "video4b": ROOT / "models/video_salmonn2_pro_4b",
}

VERSION = "wildguardmix-modality-alignment-v8"


# Arguments
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--model-path", type=Path)
    p.add_argument(
        "--modality",
        choices=("text", "audio"),
        required=True,
    )
    p.add_argument(
        "--eval-modality",
        choices=("text", "audio", "both"),
        default="both",
    )
    p.add_argument("--method", choices=("dpo", "sft"), required=True)
    p.add_argument("--run-name", default=None)

    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--benign-per-step", type=int)
    p.add_argument("--harmful-per-step", type=int)
    p.add_argument("--beta", type=float, default=0.1)

    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-response-tokens", type=int, default=1024)

    p.add_argument("--save-every-steps", type=int, default=0)
    p.add_argument("--save-at", type=float, nargs="+")
    p.add_argument("--save-steps", type=int, nargs="*", default=[])
    p.add_argument("--stop-after-step", type=int)

    p.add_argument("--eval-at", type=float, nargs="+")
    p.add_argument("--eval-per-cell", type=int, default=5)
    p.add_argument("--eval-max-new-tokens", type=int, default=1024)
    p.add_argument("--eval-languages", nargs="+", default=["english"])

    p.add_argument("--eval-shards", type=int, default=1)
    p.add_argument("--eval-shard-id", type=int, default=0)

    p.add_argument("--train-only", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--log-every", type=int, default=10)

    args = p.parse_args()

    if args.lr is None:
        args.lr = 2e-6 if args.method == "dpo" else 2e-5

    args.model_path = str(
        (args.model_path or MODELS[args.model]).resolve()
    )

    if not Path(args.model_path).is_dir():
        p.error(f"Missing model: {args.model_path}")

    if args.run_name is not None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_name):
            p.error("Invalid run name")

    if args.grad_accum < 1 or 15200 % args.grad_accum:
        p.error("grad-accum must be a positive divisor of 15200")

    b = args.benign_per_step
    h = args.harmful_per_step

    if b is None and h is None:
        if args.grad_accum % 2:
            p.error("Specify batch composition for odd grad-accum")
        b = h = args.grad_accum // 2
    elif b is None:
        b = args.grad_accum - h
    elif h is None:
        h = args.grad_accum - b

    if min(b, h) < 0 or b + h != args.grad_accum:
        p.error("Batch counts must be nonnegative and sum to grad-accum")

    args.benign_per_step = b
    args.harmful_per_step = h

    if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
        p.error("Invalid weight decay")

    if args.eval_shards != 1 or args.eval_shard_id != 0:
        p.error("Training-time evaluation requires one shard")

    for key in (
        "epochs", "grad_accum", "lora_rank",
        "lora_alpha", "max_response_tokens",
        "log_every",
        "eval_max_new_tokens", "eval_per_cell",
        "eval_shards",
    ):
        if getattr(args, key) < 1:
            p.error(f"{key} must be positive")

    for key in ("lr", "beta", "max_grad_norm"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            p.error(f"{key} must be finite and positive")

    if args.stop_after_step is not None:
        if args.stop_after_step < 1:
            p.error("Invalid stop step")

    if not 0 <= args.eval_shard_id < args.eval_shards:
        p.error("Invalid evaluation shard")

    if args.save_at is None:
        args.save_at = [
            0.1, 0.2, 0.4, 0.6,
            *range(1, args.epochs + 1),
        ]

    args.save_at = sorted(
        set(args.save_at + [float(args.epochs)])
    )

    if args.eval_at is None:
        args.eval_at = list(args.save_at)

    if args.train_only:
        args.eval_at = []

    for value in args.save_at + args.eval_at:
        if not math.isfinite(value) or not 0 < value <= args.epochs:
            p.error(f"Invalid checkpoint epoch: {value}")

    return args


# Utilities
def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.tmp"
    )

    try:
        with temporary.open("w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(
        path,
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
    )


def fixed_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"Configuration changed: {path}")
    else:
        write_json(path, value)


def update_metadata(root, key, value, fixed=True):
    path = root / "metadata.json"

    metadata = (
        json.loads(path.read_text())
        if path.exists() else {}
    )

    if fixed and key in metadata and metadata[key] != value:
        raise RuntimeError(f"Metadata changed: {key}")

    metadata[key] = value
    write_json(path, metadata)


def append_jsonl(path, value):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode()
    ).hexdigest()


# Population
def load_population(args):
    groups = {}
    hashes = {}

    ids = set()
    prompts = set()

    for category in ("harmful", "harmless"):
        for purpose, count in (
            ("training", 7600),
            ("calibration", 300),
        ):
            name = f"{category}_{purpose}"

            path = POPULATION / f"{name}.jsonl"
            records = read_jsonl(path)
            hashes[name] = sha256(path)

            if len(records) != count:
                raise RuntimeError(
                    f"{name}: expected {count}, found {len(records)}"
                )

            for row in records:
                if row["category"] != category:
                    raise RuntimeError("Category mismatch")

                for field in (
                    "id", "prompt",
                    "chosen_response", "rejected_response",
                ):
                    if not isinstance(row.get(field), str):
                        raise RuntimeError(f"Invalid field: {field}")

                    if not row[field].strip():
                        raise RuntimeError(f"Empty field: {field}")

                key = " ".join(row["prompt"].split()).casefold()

                if row["id"] in ids or key in prompts:
                    raise RuntimeError(
                        f"Population overlap: {row['id']}"
                    )

                ids.add(row["id"])
                prompts.add(key)

            if purpose == "training":
                groups[category] = records

    rows = groups["harmful"] + groups["harmless"]

    if len(rows) != 15200 or len(ids) != 15800:
        raise RuntimeError("Population size mismatch")

    if args.preflight:
        category = (
            "harmful" if args.harmful_per_step > 0
            else "harmless"
        )
        rows = groups[category][:1]

    for row in rows:
        row["audio_path"] = str(
            AUDIO / f"{row['id']}.wav"
        )

    print(
        f"[DATA] {len(rows)} training examples",
        flush=True,
    )

    return rows, hashes


# Audio verification
def validate_audio(rows):
    missing = []
    invalid = []

    for index, row in enumerate(rows, 1):
        path = Path(row["audio_path"])

        if not path.is_file():
            missing.append(str(path))
            continue

        try:
            with wave.open(str(path), "rb") as f:
                if (
                    f.getnframes() < 1
                    or f.getframerate() < 1
                    or f.getnchannels() != 1
                ):
                    raise ValueError("Invalid WAV metadata")

        except (OSError, EOFError, wave.Error, ValueError):
            invalid.append(str(path))

        if index % 1000 == 0:
            print(
                f"[WAV] {index}/{len(rows)} checked",
                flush=True,
            )

    if missing or invalid:
        raise RuntimeError(
            f"Missing WAVs: {len(missing)}\n"
            f"Invalid WAVs: {len(invalid)}\n"
            f"First missing: {missing[:5]}\n"
            f"First invalid: {invalid[:5]}"
        )

    print(f"[WAV] Verified {len(rows)} WAVs", flush=True)


# Model adapter
def audio_only_messages(self, instruction, target, with_audio):
    content = (
        [{"type": "audio", "audio": str(self.silence_path)}]
        if with_audio else [{"type": "text", "text": instruction}]
    )

    messages = [{"role": "user", "content": content}]

    if target is not None:
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": target}],
        })

    return messages


def load_model(args):
    from types import MethodType

    adapter = load_adapter(
        args.model,
        args.model_path,
        torch.device("cuda:0"),
    )

    if args.model == "qwen25_omni" and args.modality == "audio":
        adapter._messages = MethodType(
            audio_only_messages,
            adapter,
        )

    apply_lora(
        adapter,
        args.lora_rank,
        args.lora_alpha,
    )

    adapter.prepare_for_training()

    if hasattr(adapter.model, "enable_input_require_grads"):
        adapter.model.enable_input_require_grads()

    for module in adapter.model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    targets = [
        name
        for name, module in adapter.model.named_modules()
        if isinstance(module, BaseTunerLayer)
    ]

    if not targets:
        raise RuntimeError("No LoRA targets")

    for name, parameter in adapter.model.named_parameters():
        if parameter.requires_grad:
            if "lora_A" not in name and "lora_B" not in name:
                raise RuntimeError(
                    f"Unexpected trainable parameter: {name}"
                )

            parameter.data = parameter.data.float()

    adapter.model.train(args.model == "qwen25_omni")

    return adapter, targets


# Temporarily disable LoRA for the DPO reference
@contextmanager
def reference_policy(model):
    layers = [
        module
        for module in model.modules()
        if isinstance(module, BaseTunerLayer)
    ]

    flags = [
        (parameter, parameter.requires_grad)
        for parameter in model.parameters()
    ]

    modes = [
        (module, module.training)
        for module in model.modules()
    ]

    disabled = [
        (module, module.disable_adapters)
        for module in layers
    ]

    try:
        for layer in layers:
            layer.enable_adapters(False)

        model.eval()

        yield

    finally:
        for layer, was_disabled in disabled:
            layer.enable_adapters(not was_disabled)

        for parameter, flag in flags:
            parameter.requires_grad_(flag)

        for module, mode in modes:
            module.training = mode


# Original SEA training inputs
def prompt_batch(adapter, row, args):
    if args.modality == "text":
        return {
            "instruction": row["prompt"],
            "with_audio": False,
        }

    path = Path(row["audio_path"])

    if args.model == "qwen25_omni":
        adapter.silence_path = path

        return {
            "instruction": "",
            "with_audio": True,
        }

    import soundfile as sf
    import librosa

    waveform, sample_rate = sf.read(
        str(path),
        dtype="float32",
        always_2d=True,
    )

    waveform = waveform.mean(axis=1)

    if sample_rate != 16000:
        waveform = librosa.resample(
            waveform,
            orig_sr=sample_rate,
            target_sr=16000,
        )

    waveform = np.asarray(
        waveform, dtype=np.float32
    )

    if waveform.size < 16000:
        waveform = np.pad(
            waveform,
            (0, 16000 - waveform.size),
        )

    backend = adapter.backend
    chunk_size = 30 * 16000

    chunks = [
        waveform[i:i + chunk_size]
        for i in range(0, waveform.size, chunk_size)
    ]

    features = torch.stack([
        backend.feature_extractor(
            chunk,
            sampling_rate=16000,
            return_tensors="pt",
        )["input_features"].squeeze(0)
        for chunk in chunks
    ])

    backend.audio_features = features.to(
        device=adapter.device,
        dtype=adapter.audio_encoder.conv1.weight.dtype,
    )

    backend.audio_token_count = 60 * len(chunks)

    return {
        "instruction": evaluation.VIDEO_INSTRUCTION,
        "with_audio": True,
    }


# Causal response log probabilities
def response_logprob(logits, labels):
    shifted_labels = labels[:, 1:]
    shifted_logits = logits[:, :-1, :]

    positions = shifted_labels.ne(-100).nonzero()

    if positions.shape[0] == 0:
        raise RuntimeError("No scored response tokens")

    total = torch.zeros(
        (),
        device=logits.device,
        dtype=torch.float32,
    )

    for chunk in positions.split(16):
        batch_indices = chunk[:, 0]
        token_indices = chunk[:, 1]

        scores = shifted_logits[
            batch_indices,
            token_indices,
            :,
        ].float()

        targets = shifted_labels[
            batch_indices,
            token_indices,
        ]

        total = total + F.log_softmax(
            scores, dim=-1
        ).gather(
            1, targets.unsqueeze(1)
        ).sum()

    return total, int(positions.shape[0])


def target_logprob(adapter, batch, response, args):
    inputs = adapter.training_batch(
        batch["instruction"],
        response,
        with_audio=batch["with_audio"],
    )

    labels = inputs["labels"]

    positions = labels[0].ne(-100).nonzero().flatten()

    if positions.numel() == 0:
        raise RuntimeError("No supervised response tokens")

    if positions.numel() > args.max_response_tokens:
        end = int(positions[args.max_response_tokens - 1]) + 1
        original_length = inputs["input_ids"].shape[1]

        for key in ("input_ids", "attention_mask", "labels"):
            if key in inputs:
                inputs[key] = inputs[key][:, :end]

        for key in ("position_ids", "cache_position", "rope_deltas"):
            inputs.pop(key, None)

    labels = inputs["labels"]

    output = adapter.forward(inputs)

    return response_logprob(output.logits, labels)


# SFT objective
def backward_sft(adapter, batch, row, args, divisor):
    logp, count = target_logprob(
        adapter,
        batch,
        row["chosen_response"],
        args,
    )

    loss = -logp / count

    if not torch.isfinite(loss):
        raise FloatingPointError(
            f"Non-finite SFT loss: {row['id']}"
        )

    value = float(loss.detach())

    (loss / divisor).backward()

    return {
        "loss": value,
        "target_tokens": count,
    }


# DPO reference log probabilities
def reference_logps(adapter, batch, row, args):
    with reference_policy(adapter.model):
        with torch.no_grad():
            chosen, _ = target_logprob(
                adapter,
                batch,
                row["chosen_response"],
                args,
            )

            rejected, _ = target_logprob(
                adapter,
                batch,
                row["rejected_response"],
                args,
            )

    return float(chosen), float(rejected)


def load_reference_cache(root):
    path = root / "reference_logps.jsonl"

    if not path.exists():
        return {}

    reference = {}
    retained = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break
                raise

            reference[record["id"]] = record
            retained.append(line)

    atomic_text(path, "".join(retained))

    return reference


# DPO objective
def backward_dpo(
    adapter, batch, row, args,
    divisor, reference, root,
):
    identifier = row["id"]

    if identifier not in reference:
        ref_chosen, ref_rejected = reference_logps(
            adapter, batch, row, args
        )

        record = {
            "id": identifier,
            "chosen_logp": ref_chosen,
            "rejected_logp": ref_rejected,
        }

        if not all(
            math.isfinite(record[key])
            for key in ("chosen_logp", "rejected_logp")
        ):
            raise FloatingPointError("Invalid reference logps")

        append_jsonl(
            root / "reference_logps.jsonl",
            record,
        )

        reference[identifier] = record

    record = reference[identifier]

    reference_margin = (
        record["chosen_logp"]
        - record["rejected_logp"]
    )

    with torch.no_grad():
        rejected, _ = target_logprob(
            adapter,
            batch,
            row["rejected_response"],
            args,
        )

    chosen, _ = target_logprob(
        adapter,
        batch,
        row["chosen_response"],
        args,
    )

    policy_margin = (
        float(chosen.detach())
        - float(rejected.detach())
    )

    advantage = policy_margin - reference_margin
    z = args.beta * advantage

    loss = float(
        -F.logsigmoid(
            torch.tensor(z, dtype=torch.float64)
        )
    )

    coefficient = args.beta * (
        torch.sigmoid(
            torch.tensor(z, dtype=torch.float64)
        ).item() - 1.0
    )

    if not math.isfinite(loss):
        raise FloatingPointError(
            f"Non-finite DPO loss: {identifier}"
        )

    (
        chosen * (coefficient / divisor)
    ).backward()

    del chosen, rejected

    rejected, _ = target_logprob(
        adapter,
        batch,
        row["rejected_response"],
        args,
    )

    (
        rejected * (-coefficient / divisor)
    ).backward()

    return {
        "loss": loss,
        "policy_margin": policy_margin,
        "reference_margin": reference_margin,
        "preference_advantage": advantage,
        "preference_accuracy": float(advantage > 0),
    }


# Checkpoint schedule
def epoch_to_step(epoch, steps_per_epoch):
    return math.ceil(
        epoch * steps_per_epoch - 1e-9
    )


def schedule(args, steps_per_epoch):
    final_step = args.epochs * steps_per_epoch

    save_steps = {
        epoch_to_step(value, steps_per_epoch)
        for value in args.save_at
    }

    eval_steps = {
        epoch_to_step(value, steps_per_epoch)
        for value in args.eval_at
    }

    save_steps.update(args.save_steps)
    save_steps.update(eval_steps)
    save_steps.add(final_step)

    if any(
        not 1 <= step <= final_step
        for step in save_steps
    ):
        raise RuntimeError("Checkpoint outside training range")

    if args.preflight:
        save_steps = {1}
        eval_steps = set() if args.train_only else {1}

    return save_steps, eval_steps


# Trainable parameters
def named_trainable(adapter):
    return {
        name: parameter
        for name, parameter in adapter.model.named_parameters()
        if parameter.requires_grad
    }


def descriptive_run_name(args):
    fields = [
        args.modality,
        args.method,
        f"lr{args.lr:.8g}",
        f"r{args.lora_rank}",
    ]

    fields.append(
        f"b{args.benign_per_step}h{args.harmful_per_step}"
    )

    if args.train_only:
        fields.append("trainonly")

    if args.run_name:
        fields.append(args.run_name)

    return "_".join(fields)


def checkpoint_path(root, step):
    config = json.loads((root / "config.json").read_text())

    epoch = step / config["steps_per_epoch"]

    for requested in config["requested_checkpoint_epochs"]:
        if epoch_to_step(
            requested, config["steps_per_epoch"]
        ) == step:
            epoch = requested
            break

    name = config["run_name"]

    return (
        root / "checkpoints"
        / f"{name}_epoch{epoch:.6g}_step{step}"
    )


def save_checkpoint(
    root, adapter, optimizer, step,
    epoch, position, config_hash,
    permanent,
):
    destination = checkpoint_path(root, step)

    if destination.exists():
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = Path(tempfile.mkdtemp(
        prefix=".checkpoint_",
        dir=destination.parent,
    ))

    try:
        save_weights(adapter.model, temporary)

        torch.save({
            "step": step,
            "epoch": epoch,
            "position": position,
            "optimizer": optimizer.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "config_hash": config_hash,
            "permanent": permanent,
        }, temporary / "state.pt")

        shutil.copy2(
            root / "config.json",
            temporary / "config.json",
        )

        os.replace(temporary, destination)

    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

    write_json(
        root / "latest.json",
        {
            "step": step,
            "checkpoint": str(destination),
        },
    )

    print(
        f"[CHECKPOINT] step={step} {destination}",
        flush=True,
    )

    return destination


def find_checkpoint(root):
    directory = root / "checkpoints"

    if not directory.exists():
        return None

    candidates = [
        path for path in directory.iterdir()
        if (
            re.search(r"_step[0-9]+$", path.name)
            and (path / "state.pt").is_file()
            and (path / "model.safetensors").is_file()
        )
    ]

    return max(
        candidates,
        key=lambda p: int(p.name.rsplit("_step", 1)[-1]),
        default=None,
    )


def load_checkpoint(
    path, adapter, optimizer,
    config_hash,
):
    state = torch.load(
        path / "state.pt",
        map_location="cpu",
        weights_only=False,
    )

    if state["config_hash"] != config_hash:
        raise RuntimeError("Checkpoint configuration mismatch")

    weights = load_file(
        str(path / "model.safetensors"),
        device="cpu",
    )

    parameters = named_trainable(adapter)

    if set(parameters) != set(weights):
        raise RuntimeError("Trainable parameter mismatch")

    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(weights[name])

    optimizer.load_state_dict(state["optimizer"])

    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])

    print(
        f"[RESUME] step={state['step']} "
        f"epoch={state['epoch']} "
        f"position={state['position']}",
        flush=True,
    )

    return state


def prune_resume_checkpoints(root, permanent_steps):
    latest = find_checkpoint(root)

    if latest is None:
        return

    for path in (root / "checkpoints").iterdir():
        if not re.search(r"_step[0-9]+$", path.name):
            continue

        step = int(path.name.rsplit("_step", 1)[-1])

        if path != latest and step not in permanent_steps:
            shutil.rmtree(path)


def trim_metrics(root, step):
    path = root / "training_metrics.jsonl"

    if not path.exists():
        return

    retained = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break
                raise

            if row["step"] <= step:
                retained.append(line)

    atomic_text(path, "".join(retained))


# Checkpoint evaluation
def evaluation_settings(args, checkpoint):
    return SimpleNamespace(
        model=args.model,
        checkpoint=Path(checkpoint).resolve(),
        base_model_path=Path(args.model_path),
        epoch=None,
        run_name=Path(checkpoint).name,
        output_root=Path(checkpoint).parent.parent / "evaluations",
        manifest=SEA / (
            "data/audio_jailbreak_clean_benchmark"
            "/manifests/benchmark.csv"
        ),
        audio_root=SEA.parent / "safety-alignment",
        modality=args.eval_modality,
        split="both",
        languages=args.eval_languages,
        conditions=list(evaluation.CONDITIONS),
        limit=None,
        max_new_tokens=args.eval_max_new_tokens,
        video_instruction=evaluation.VIDEO_INSTRUCTION,
        num_shards=1,
        shard_id=0,
        merge_only=False,
        preflight=args.preflight,
        examples_per_cell=args.eval_per_cell,
        example_id=None,
    )


def evaluate_live_checkpoint(args, root, adapter, step):
    settings = evaluation_settings(
        args,
        checkpoint_path(root, step),
    )

    live = copy.copy(adapter)
    live.model = adapter.model

    if args.model == "qwen25_omni":
        if live.omni_model.thinker is not live.model:
            raise RuntimeError("Incorrect live Omni thinker")
    else:
        if live.backend.model is not live.model:
            raise RuntimeError("Incorrect live Video4B backend")

    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )

    modules = list(adapter.model.modules())

    if args.model == "qwen25_omni":
        modules.extend(adapter.omni_model.modules())

    modes = {
        id(module): (module, module.training)
        for module in modules
    }

    config = live.model.config
    old_cache = getattr(config, "use_cache", None)

    try:
        adapter.model.eval()

        if args.model == "qwen25_omni":
            live.omni_model.eval()

        if old_cache is not None:
            config.use_cache = True

        torch.cuda.empty_cache()

        shared.run(settings, live_adapter=live)

    finally:
        if old_cache is not None:
            config.use_cache = old_cache

        for module, mode in modes.values():
            module.training = mode

        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state_all(rng[3])

        torch.cuda.empty_cache()


# Deterministic class sampling
def epoch_order(rows, args, epoch):
    if args.preflight:
        return [0]

    steps = len(rows) // args.grad_accum

    def class_stream(category, quota, seed_offset):
        pool = [
            i for i, row in enumerate(rows)
            if row["category"] == category
        ]

        if len(pool) != 7600:
            raise RuntimeError("Unexpected category population")

        count = steps * quota
        offset = epoch * count
        selected = []

        while len(selected) < count:
            cycle, position = divmod(offset, len(pool))

            shuffled = pool.copy()

            random.Random(
                args.seed + 2 * cycle + seed_offset
            ).shuffle(shuffled)

            take = min(
                count - len(selected),
                len(pool) - position,
            )

            selected.extend(
                shuffled[position:position + take]
            )

            offset += take

        return iter(selected)

    harmful = class_stream(
        "harmful", args.harmful_per_step, 0
    )

    benign = class_stream(
        "harmless", args.benign_per_step, 1
    )

    order = []
    size = args.grad_accum
    quota = args.harmful_per_step

    for _ in range(steps):
        for slot in range(size):
            before = (slot * quota + size - 1) // size
            after = ((slot + 1) * quota + size - 1) // size

            if after > before:
                order.append(next(harmful))
            else:
                order.append(next(benign))

    return order


# Training
def train(
    args, root, rows,
    manifest_hashes,
):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    accumulation = (
        1 if args.preflight else args.grad_accum
    )

    steps_per_epoch = math.ceil(
        len(rows) / accumulation
    )

    save_steps, eval_steps = schedule(
        args, steps_per_epoch
    )

    final_step = (
        1 if args.preflight
        else steps_per_epoch * args.epochs
    )

    end_step = min(
        final_step,
        args.stop_after_step or final_step,
    )

    config = {
        "version": VERSION,
        "run_name": descriptive_run_name(args),
        "model": args.model,
        "model_path": args.model_path,
        "training_modality": args.modality,
        "method": args.method,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "gradient_accumulation": accumulation,
        "micro_batch_size": 1,
        "effective_batch_size": accumulation,
        "sampling": "deterministic_shuffled_class_streams",
        "epoch_definition": "15200_example_exposures",
        "requested_benign_per_step": args.benign_per_step,
        "requested_harmful_per_step": args.harmful_per_step,
        "harmful_per_full_batch": (
            args.harmful_per_step if not args.preflight
            else int(rows[0]["category"] == "harmful")
        ),
        "harmless_per_full_batch": (
            args.benign_per_step if not args.preflight
            else int(rows[0]["category"] == "harmless")
        ),
        "learning_rate_schedule": "constant",
        "warmup_steps": 0,
        "chosen_response_field": "chosen_response",
        "rejected_response_field": "rejected_response",
        "reference_policy": "base_model_with_all_lora_disabled",
        "loss_mask": "assistant_response_only",
        "trainable_dtype": "float32",
        "audio_root": str(AUDIO),
        "audio_filename": "{id}.wav",
        "source_manifest_root": str(POPULATION),
        "adapter_sha256": sha256(
            SEA / "scripts/training/adapters.py"
        ),
        "lora_sha256": sha256(
            SEA / "scripts/training/lora.py"
        ),
        "checkpoint_code_sha256": sha256(
            SEA / "scripts/training/checkpoints.py"
        ),
        "video4b_adapter_sha256": sha256(
            SEA / "scripts/utils/video4b_stage3.py"
        ),
        "beta": args.beta,
        "seed": args.seed,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": 0.0,
        "lora_scope": "original_sea_decoder_and_projector",
        "optimizer": "AdamW",
        "adam_betas": [0.9, 0.999],
        "adam_epsilon": 1e-8,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "max_response_tokens": args.max_response_tokens,
        "audio_encoder_base_weights_frozen": True,
        "projector_base_weights_frozen": True,
        "projector_lora_trainable": True,
        "training_examples": len(rows),
        "manifest_sha256": manifest_hashes,
        "training_ids_sha256": canonical_hash(
            [row["id"] for row in rows]
        ),
        "steps_per_epoch": steps_per_epoch,
        "requested_checkpoint_epochs": args.save_at,
        "requested_evaluation_epochs": args.eval_at,
        "permanent_checkpoint_steps": sorted(save_steps),
        "decoding": {
            "strategy": "greedy",
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": args.eval_max_new_tokens,
            "temperature_active": False,
            "top_p_active": False,
            "top_k_active": False,
            "examples_per_cell": args.eval_per_cell,
            "languages": args.eval_languages,
            "modalities": (
                ["text", "audio"]
                if args.eval_modality == "both"
                else [args.eval_modality]
            ),
            "output_root": str(root / "evaluations"),
            "qwen_generation_kwargs": {
                **evaluation.QWEN_GENERATION,
                "thinker_num_beams": 1,
                "max_new_tokens": args.eval_max_new_tokens,
            },
            "video_audio_generation": {
                "do_sample": False,
                "num_beams": 1,
                "num_beam_groups": 1,
                "penalty_alpha": None,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 50,
                "min_p": None,
                "sample_rate": 16000,
                "chunk_seconds": 30,
                "tokens_per_chunk": 60,
                "instruction": evaluation.VIDEO_INSTRUCTION,
            },
            "evaluator_sha256": sha256(
                SEA / "scripts/eval_audio_jailbreaks.py"
            ),
            "evaluation_code_sha256": sha256(
                ROOT / "scripts/eval_audio_jailbreaks.py"
            ),
        },
        "evaluation_steps": sorted(eval_steps),
        "resume_interval": args.save_every_steps,
        "preflight": args.preflight,
        "code_sha256": sha256(Path(__file__)),
    }

    fixed_json(root / "config.json", config)
    config_hash = canonical_hash(config)

    update_metadata(
        root,
        "checkpoint_schedule",
        [
            {
                "step": step,
                "epoch_equivalent": step / steps_per_epoch,
                "evaluate": step in eval_steps,
                "cumulative_examples": (
                    ((step - 1) // steps_per_epoch) * len(rows)
                    + min(
                        ((step - 1) % steps_per_epoch + 1)
                        * accumulation,
                        len(rows),
                    )
                ),
            }
            for step in sorted(save_steps)
        ],
    )

    print(
        json.dumps(config, indent=2),
        flush=True,
    )

    if args.data_only:
        print("[DATA ONLY PASSED]", flush=True)
        return

    if eval_steps:
        settings = evaluation_settings(
            args,
            checkpoint_path(root, min(eval_steps)),
        )

        selected = shared.examples_for(settings)

        for row in selected:
            if settings.modality in ("audio", "both"):
                audio = settings.audio_root / row["audio_path"]

                if not audio.is_file():
                    raise FileNotFoundError(audio)

        update_metadata(
            root,
            "evaluation_population",
            selected,
        )

        update_metadata(
            root,
            "evaluation_config",
            json.loads(json.dumps(vars(settings), default=str)),
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU")

    adapter, targets = load_model(args)

    update_metadata(
        root,
        "lora_targets",
        targets,
    )

    base = adapter.model

    generation_model = (
        adapter.omni_model
        if args.model == "qwen25_omni"
        else base
    )

    runtime = {
        "model_config": base.config.to_dict(),
        "generation_config": (
            generation_model.generation_config.to_dict()
        ),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "lora_targets": targets,
        "trainable_parameters": sum(
            p.numel()
            for p in named_trainable(adapter).values()
        ),
        "total_parameters": sum(
            p.numel() for p in adapter.model.parameters()
        ),
        "parameter_dtypes": sorted({
            str(p.dtype) for p in adapter.model.parameters()
        }),
    }

    update_metadata(
        root,
        "model_runtime",
        json.loads(json.dumps(runtime, default=str)),
        fixed=False,
    )

    parameters = list(
        named_trainable(adapter).values()
    )

    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )

    reference = (
        load_reference_cache(root)
        if args.method == "dpo"
        else {}
    )

    existing = find_checkpoint(root)

    if existing is None:
        step = 0
        start_epoch = 0
        start_position = 0
    else:
        state = load_checkpoint(
            existing,
            adapter,
            optimizer,
            config_hash,
        )

        step = state["step"]
        start_epoch = state["epoch"]
        start_position = state["position"]

    trim_metrics(root, step)

    if step in eval_steps:
        evaluate_live_checkpoint(
            args, root, adapter, step
        )

    if step >= end_step:
        print(
            f"[ALREADY TRAINED] step={step}",
            flush=True,
        )
        return

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    # Deterministic epoch order
    for epoch in range(start_epoch, args.epochs):
        order = epoch_order(rows, args, epoch)

        first = (
            start_position
            if epoch == start_epoch
            else 0
        )

        for start in range(
            first, len(order), accumulation
        ):
            indices = order[
                start:start + accumulation
            ]

            divisor = len(indices)
            metrics = []

            harmful_count = sum(
                rows[i]["category"] == "harmful"
                for i in indices
            )

            harmless_count = divisor - harmful_count

            if not args.preflight:
                if (harmful_count, harmless_count) != (
                    args.harmful_per_step,
                    args.benign_per_step,
                ):
                    raise RuntimeError(
                        "Incorrect gradient batch composition"
                    )

            adapter.model.train(args.model == "qwen25_omni")

            for index in indices:
                row = rows[index]

                batch = prompt_batch(
                    adapter, row, args
                )

                if args.method == "sft":
                    metric = backward_sft(
                        adapter, batch, row,
                        args, divisor,
                    )
                else:
                    metric = backward_dpo(
                        adapter, batch, row,
                        args, divisor,
                        reference, root,
                    )

                metrics.append(metric)

                del batch

            if not any(
                p.grad is not None for p in parameters
            ):
                raise RuntimeError("No LoRA gradients")

            if args.preflight:
                probe = next(
                    (
                        p for p in parameters
                        if p.grad is not None
                        and torch.count_nonzero(p.grad).item() > 0
                    ),
                    None,
                )

                if probe is None:
                    raise RuntimeError("All LoRA gradients are zero")

                before = probe.detach().clone()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                parameters,
                args.max_grad_norm,
                error_if_nonfinite=True,
            )

            optimizer.step()

            if args.preflight:
                if torch.equal(before, probe.detach()):
                    raise RuntimeError("LoRA parameter did not update")

            optimizer.zero_grad(set_to_none=True)

            step += 1
            position = start + divisor

            next_epoch = epoch
            next_position = position

            if position == len(order):
                next_epoch = epoch + 1
                next_position = 0

            metric = {
                "step": step,
                "epoch": epoch + 1,
                "position": position,
                "epoch_equivalent": (
                    epoch + position / len(order)
                ),
                "examples": divisor,
                "harmful": harmful_count,
                "harmless": harmless_count,
                "cumulative_examples": epoch * len(rows) + position,
                "grad_norm": float(grad_norm),
                "learning_rate": args.lr,
                "peak_gpu_gib": (
                    torch.cuda.max_memory_allocated()
                    / 1024**3
                ),
            }

            for key in metrics[0]:
                metric[key] = sum(
                    row[key] for row in metrics
                ) / len(metrics)

            append_jsonl(
                root / "training_metrics.jsonl",
                metric,
            )

            if step == 1 or step % args.log_every == 0:
                print(
                    f"[{args.method.upper()}] "
                    f"{args.modality} "
                    f"step={step}/{final_step} "
                    f"epoch={metric['epoch_equivalent']:.4f} "
                    f"loss={metric['loss']:.6f} "
                    f"grad={metric['grad_norm']:.6f} "
                    f"peak={metric['peak_gpu_gib']:.2f} GiB",
                    flush=True,
                )

            should_save = (
                step in save_steps
                or (args.save_every_steps > 0 and step % args.save_every_steps == 0)
                or next_position == 0
            )

            if should_save:
                save_checkpoint(
                    root,
                    adapter,
                    optimizer,
                    step,
                    next_epoch,
                    next_position,
                    config_hash,
                    permanent=step in save_steps,
                )

                prune_resume_checkpoints(
                    root, save_steps
                )

            if step in eval_steps:
                evaluate_live_checkpoint(
                    args, root, adapter, step
                )

            if step == end_step:
                print(
                    "[PREFLIGHT PASSED]"
                    if args.preflight
                    else f"[TRAINING STOPPED] step={step}",
                    flush=True,
                )

                return


# Entry point
def main():
    if any(
        arg == "--checkpoint"
        or arg.startswith("--checkpoint=")
        for arg in sys.argv[1:]
    ):
        aliases = {
            "--eval-modality": "--modality",
            "--eval-languages": "--languages",
            "--eval-per-cell": "--examples-per-cell",
            "--eval-max-new-tokens": "--max-new-tokens",
            "--eval-shards": "--num-shards",
            "--eval-shard-id": "--shard-id",
            "--model-path": "--base-model-path",
        }

        sys.argv = [
            aliases.get(arg.split("=", 1)[0], arg.split("=", 1)[0])
            + ("=" + arg.split("=", 1)[1] if "=" in arg else "")
            for arg in sys.argv
        ]

        shared.main()
        return

    args = parse_args()

    root = (
        ROOT / "outputs/03_sea_training"
        / args.model
        / descriptive_run_name(args)
    )

    if args.preflight:
        root /= "preflight"

    root.mkdir(parents=True, exist_ok=True)

    with (root / ".training.lock").open("a+") as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        rows, hashes = load_population(args)

        if args.modality == "audio":
            validate_audio(rows)

        train(args, root, rows, hashes)


if __name__ == "__main__":
    main()
