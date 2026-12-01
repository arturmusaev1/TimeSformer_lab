"""Group-aware UCF101 splits and chronological video sampling."""

import hashlib
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Video:
    relative_path: str
    label: int
    group: int


def read_official_list(path, labels):
    videos = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        relative_path = line.split()[0]
        action, filename = relative_path.split("/")
        if action not in labels:
            continue
        match = re.fullmatch(rf"v_{re.escape(action)}_g(\d+)_c\d+\.avi", filename)
        if match is None:
            raise ValueError(f"Unexpected UCF101 filename: {relative_path}")
        videos.append(Video(relative_path, labels[action], int(match[1])))
    return videos


def make_splits(root, lists, classes, fold, val_fraction, seed):
    labels = {name: index for index, name in enumerate(classes)}
    official_train = read_official_list(lists / f"trainlist{fold:02}.txt", labels)
    test = read_official_list(lists / f"testlist{fold:02}.txt", labels)
    rng = random.Random(seed)
    validation_groups = set()
    for name, label in labels.items():
        groups = sorted({video.group for video in official_train if video.label == label})
        if len(groups) < 2 or not any(video.label == label for video in test):
            raise ValueError(f"{name} needs at least two training groups and test videos")
        rng.shuffle(groups)
        count = min(len(groups) - 1, max(1, math.floor(len(groups) * val_fraction + 0.5)))
        validation_groups.update((label, group) for group in groups[:count])

    splits = {"train": [], "validation": [], "test": test}
    for video in official_train:
        split = "validation" if (video.label, video.group) in validation_groups else "train"
        splits[split].append(video)

    paths = set()
    groups = set()
    for videos in splits.values():
        split_paths = {(root / video.relative_path).resolve(strict=True) for video in videos}
        split_groups = {(video.label, video.group) for video in videos}
        if len(split_paths) != len(videos) or paths & split_paths or groups & split_groups:
            raise ValueError("Duplicate video or group overlap in UCF101 splits")
        paths.update(split_paths)
        groups.update(split_groups)
        videos.sort(key=lambda video: video.relative_path)
    kept = {}
    exclusions = []
    for split in ("test", "validation", "train"):
        retained = []
        for video in splits[split]:
            checksum = hashlib.sha256()
            with (root / video.relative_path).open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    checksum.update(block)
            digest = checksum.hexdigest()
            other_split, other_path = kept.setdefault(
                digest, (split, video.relative_path)
            )
            if other_split != split:
                exclusions.append({
                    "split": split,
                    "relative_path": video.relative_path,
                    "retained_split": other_split,
                    "retained_path": other_path,
                    "sha256": digest,
                })
            else:
                retained.append(video)
        if {video.label for video in retained} != set(labels.values()):
            raise ValueError(f"{split} lost a class after removing duplicate files")
        splits[split] = retained
    return splits, exclusions


def sample_indices(video_length, num_frames):
    return np.rint(np.linspace(0, video_length - 1, num_frames)).astype(int)


def read_sample(path, num_frames, video_length=None):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        if video_length is None:
            video_length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if video_length <= 0:
            return None

        frames = []
        current_index = -1
        for index in sample_indices(video_length, num_frames):
            if index != current_index:
                while current_index < index:
                    if not capture.grab():
                        return None
                    current_index += 1
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index}: {path}")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
        return frames
    finally:
        capture.release()


def decode_frames(path, num_frames):
    frames = read_sample(path, num_frames)
    if frames is not None:
        return frames

    # Some AVI headers overstate the number of frames. Count the readable
    # frames and apply the same sampling rule to the actual video length.
    capture = cv2.VideoCapture(str(path))
    try:
        count = 0
        while capture.grab():
            count += 1
    finally:
        capture.release()
    frames = read_sample(path, num_frames, video_length=count)
    if frames is None:
        raise ValueError(f"Cannot sample decodable frames: {path}")
    return frames


class UCF101Clips(Dataset):
    def __init__(self, root: Path, videos, processor, num_frames):
        self.root = root
        self.videos = videos
        self.processor = processor
        self.num_frames = num_frames

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, index):
        video = self.videos[index]
        frames = decode_frames(self.root / video.relative_path, self.num_frames)
        pixel_values = self.processor(frames, return_tensors="pt")["pixel_values"][0]
        return pixel_values, video.label
