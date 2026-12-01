"""Train and compare two TimeSformer checkpoints on UCF101."""

import argparse
import csv
import json
import os
import platform
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader
from transformers import TimesformerForVideoClassification, VideoMAEImageProcessor

from data import UCF101Clips, make_splits

CHECKPOINT = "facebook/timesformer-base-finetuned-k400"
DEFAULT_CLASSES = ["Archery", "Biking", "Diving", "PlayingGuitar", "Swing"]
STAGES = ("head", "head_last_block")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-5)
    args = parser.parse_args()
    if not 5 <= len(args.classes) <= 10 or len(set(args.classes)) != len(args.classes):
        parser.error("--classes must contain 5–10 distinct UCF101 class names")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    if min(args.batch_size, args.head_epochs, args.finetune_epochs) < 1 or args.workers < 0:
        parser.error("batch size and epoch counts must be positive, workers nonnegative")
    if not all(np.isfinite(lr) and lr > 0 for lr in (args.head_lr, args.finetune_lr)):
        parser.error("learning rates must be finite and positive")
    if not all(0 <= seed < 2**32 for seed in (args.seed, args.split_seed)):
        parser.error("--seed and --split-seed must be between 0 and 2**32 - 1")
    return args


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(1)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")


def epoch(model, loader, device, optimizer=None, *, train_last_block=False):
    training = optimizer is not None
    model.train(training)
    if training:
        # Keep the frozen backbone in evaluation mode, including any frozen dropout.
        model.timesformer.eval()
        if train_last_block:
            model.timesformer.encoder.layer[-1].train()

    num_classes = model.config.num_labels
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    loss_sum = 0.0
    with torch.set_grad_enabled(training):
        for pixels, labels in loader:
            pixels = pixels.to(device, non_blocking=True)
            targets = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(pixel_values=pixels, labels=targets)
            if training:
                output.loss.backward()
                optimizer.step()

            predictions = output.logits.detach().argmax(dim=-1).cpu()
            matrix += torch.bincount(
                labels * num_classes + predictions, minlength=num_classes**2
            ).reshape(num_classes, num_classes)
            loss_sum += output.loss.item() * labels.numel()

    true_positive = matrix.diag().double()
    denominator = matrix.sum(0) + matrix.sum(1)
    count = int(matrix.sum())
    return {
        "loss": loss_sum / count,
        "accuracy": true_positive.sum().item() / count,
        "macro_f1": (2 * true_positive / denominator.clamp_min(1)).mean().item(),
        "confusion_matrix": matrix.tolist(),
        "videos": count,
    }


def train_stage(model, loaders, device, output, epochs, lr, train_last_block):
    model.requires_grad_(False)
    model.classifier.requires_grad_(True)
    if train_last_block:
        model.timesformer.encoder.layer[-1].requires_grad_(True)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    history = []
    best = None
    fit_seconds = 0.0
    start = perf_counter()
    for number in range(1, epochs + 1):
        fit_start = perf_counter()
        train_metrics = epoch(
            model, loaders["train"], device, optimizer, train_last_block=train_last_block
        )
        fit_seconds += perf_counter() - fit_start
        validation = epoch(model, loaders["validation"], device)
        history.append({"epoch": number, "train": train_metrics, "validation": validation})
        print(
            f"{output.name} {number}/{epochs} | "
            f"train loss={train_metrics['loss']:.4f} | "
            f"val accuracy={validation['accuracy']:.4f} "
            f"macro-F1={validation['macro_f1']:.4f}",
            flush=True,
        )
        score = validation["macro_f1"], validation["accuracy"]
        if best is None or score > best:
            best = score
            best_epoch = number
            model.save_pretrained(output / "checkpoint")
        write_json(output / "history.json", history)

    return {
        "best_epoch": best_epoch,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "learning_rate": lr,
        "train_seconds": fit_seconds,
        "stage_seconds_including_validation_and_saves": perf_counter() - start,
    }


def main():
    args = parse_args()
    seed_everything(args.seed)
    cv2.setNumThreads(1)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu, cuda or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested CUDA device is unavailable")

    splits, excluded_duplicates = make_splits(
        args.data_root, args.split_dir, args.classes, args.fold, args.val_fraction, args.split_seed
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "splits.json", {
        split: [asdict(video) for video in videos] for split, videos in splits.items()
    })
    write_json(args.output / "excluded_duplicates.json", excluded_duplicates)

    # Load the whole Kinetics checkpoint before replacing its task-specific head.
    model = TimesformerForVideoClassification.from_pretrained(CHECKPOINT)
    revision = model.config._commit_hash
    processor = VideoMAEImageProcessor.from_pretrained(CHECKPOINT, revision=revision)
    model.num_labels = len(args.classes)
    model.classifier = torch.nn.Linear(model.config.hidden_size, model.num_labels)
    torch.nn.init.normal_(model.classifier.weight, std=model.config.initializer_range)
    torch.nn.init.zeros_(model.classifier.bias)
    model.config.id2label = dict(enumerate(args.classes))
    model.config.label2id = {name: index for index, name in enumerate(args.classes)}
    num_frames = model.config.num_frames
    processor.save_pretrained(args.output)

    run = {
        "arguments": vars(args),
        "pretrained_checkpoint": CHECKPOINT,
        "checkpoint_revision": revision,
        "sampling": {
            "frames": num_frames,
            "method": "round(linspace(0, frame_count - 1, num_frames))",
            "clip_policy": "one chronological clip over the whole video for every split",
        },
        "preprocessing": {
            "color_order": "RGB",
            "rescale_factor": processor.rescale_factor,
            "mean": processor.image_mean,
            "std": processor.image_std,
            "resize": processor.size,
            "crop": processor.crop_size,
            "resample": processor.resample,
        },
        "environment": {
            "platform": platform.platform(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda": torch.version.cuda,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "opencv": cv2.__version__,
            "precision": "float32",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "split_sizes": {name: len(videos) for name, videos in splits.items()},
        "cross_split_duplicates_excluded": len(excluded_duplicates),
        "checkpoint_selection": "highest validation macro-F1, then accuracy, then earliest epoch",
        "stages": {},
    }
    write_json(args.output / "run.json", run)

    loaders = {
        split: DataLoader(
            UCF101Clips(args.data_root, videos, processor, num_frames),
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(args.seed + index),
        )
        for index, (split, videos) in enumerate(splits.items())
    }

    model.to(device)
    for index, (stage, epochs, lr) in enumerate(zip(
        STAGES, (args.head_epochs, args.finetune_epochs), (args.head_lr, args.finetune_lr)
    )):
        if index:
            model = TimesformerForVideoClassification.from_pretrained(
                args.output / STAGES[0] / "checkpoint"
            ).to(device)
        run["stages"][stage] = train_stage(
            model, loaders, device, args.output / stage, epochs, lr,
            train_last_block=index == 1,
        )
        write_json(args.output / "run.json", run)
        del model

    results = {}
    for stage in STAGES:
        model = TimesformerForVideoClassification.from_pretrained(
            args.output / stage / "checkpoint"
        ).to(device)
        metrics = epoch(model, loaders["test"], device)
        results[stage] = metrics
        with (args.output / stage / "confusion_matrix.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["true / predicted", *args.classes])
            writer.writerows(zip(args.classes, *np.asarray(metrics["confusion_matrix"]).T))
        print(f"test {stage} | accuracy={metrics['accuracy']:.4f} "
              f"macro-F1={metrics['macro_f1']:.4f}", flush=True)
        del model
    write_json(args.output / "test_metrics.json", {"classes": args.classes, **results})


if __name__ == "__main__":
    main()
