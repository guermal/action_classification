#!/usr/bin/env python3
"""
Build precomputed frame index and filtered samples for action classification.

This script scans all samples (train/val) to:
- Convert action timespans to frame windows using actual FPS
- Collect valid frame indices per (video_id, track_id, timespan) where the track exists in PKL
- Drop samples with zero valid frames (optionally min_frames threshold)
- Save:
  - precomputed_index_{split}.pkl: dict with keys "video|track|start|end" -> {valid_frames, fps}
  - filtered_samples_{split}.json: list of [video, track_id, action_start, action_end, action_class]

Use --subset to limit processing to a subset (e.g., tiny) for quick tests; by default processes full splits.
"""

import os
import json
import math
import pickle
import argparse
import logging
from typing import Dict, List, Tuple, Any

import boto3
import cv2
import numpy as np


# S3 configuration - must match loader
source_bucket = 'scalable-training-dataset'
prefix_grounding = 'gemini_fine_tuning/32k/grounding_results/'
prefix_results = 'gemini_fine_tuning/32k/people_masks/'
prefix_videos = 'Simone_28_full/videos'


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def make_key(video_id: str, track_id: int, action_start: float, action_end: float, precision: int = 3) -> str:
    return f"{video_id}|{track_id}|{action_start:.{precision}f}|{action_end:.{precision}f}"


def load_split_lookup() -> Dict[str, List[str]]:
    path = '/home/ec2-user/split_lookup.pkl'
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_training_subsets() -> Dict[str, Any]:
    path = '/home/ec2-user/training_subsets.json'
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}


def load_annotations() -> Dict[str, Any]:
    with open('/home/ec2-user/train.json', 'r') as f:
        return json.load(f)


def get_video_fps_and_total(local_path: str) -> Tuple[float, int]:
    cap = cv2.VideoCapture(local_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {local_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not fps or fps <= 0:
        raise RuntimeError(f"Invalid FPS {fps} for video {local_path}")
    return fps, total


def cache_video(s3, video_id: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    local_path = os.path.join(cache_dir, f"{video_id}.mp4")
    if os.path.exists(local_path):
        return local_path
    key = os.path.join(prefix_videos, f"{video_id}.mp4")
    s3.download_file(source_bucket, key, local_path)
    return local_path


def safe_remove(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def load_grounding(s3, video_id: str) -> List[Dict[str, Any]]:
    key = os.path.join(prefix_grounding, f"{video_id}.mp4_results.json")
    obj = s3.get_object(Bucket=source_bucket, Key=key)
    return json.loads(obj['Body'].read().decode('utf-8'))


def load_pkl(s3, video_id: str) -> Dict[int, Dict[int, Any]]:
    key = os.path.join(prefix_results, f"{video_id}.pkl")
    obj = s3.get_object(Bucket=source_bucket, Key=key)
    data = pickle.loads(obj['Body'].read())
    # Ensure int keys
    fixed = {}
    for k, v in data.items():
        try:
            fixed[int(k)] = v
        except Exception:
            continue
    return fixed


def compute_action_frame_window(fps: float, total_frames: int, start_s: float, end_s: float) -> Tuple[int, int]:
    start_f = max(0, int(math.floor(start_s * fps)))
    end_f = min(total_frames - 1, int(math.ceil(end_s * fps)))
    if end_f < start_f:
        end_f = start_f
    return start_f, end_f


def process_split(split: str, subset: str, out_dir: str, min_frames: int) -> None:
    s3 = boto3.client('s3')
    split_lookup = load_split_lookup()
    subsets = load_training_subsets()
    annotations = load_annotations()

    # Determine video list
    if subset and subset != 'full' and split == 'train' and subsets.get(subset):
        videos = subsets[subset]['videos']
    else:
        videos = list(split_lookup.get(split, []))

    logger.info(f"Processing split='{split}', videos={len(videos)} subset='{subset}'")

    index: Dict[str, Dict[str, Any]] = {}
    filtered_samples: List[List[Any]] = []

    cache_dir = "/tmp/video_cache_index"

    kept = 0
    dropped_zero = 0
    dropped_short = 0

    # Issue logs (bounded in size by sampling)
    examples_missing_all: List[str] = []  # no frames at all in window
    examples_partial: List[str] = []      # some frames missing within window
    max_examples = 50

    for vid in videos:
        local_video = None
        try:
            try:
                grounding = load_grounding(s3, vid)
            except Exception as e:
                logger.warning(f"Skip video {vid}: failed to load grounding: {e}")
                continue

            try:
                local_video = cache_video(s3, vid, cache_dir)
                fps, total = get_video_fps_and_total(local_video)
            except Exception as e:
                logger.warning(f"Skip video {vid}: failed to get fps: {e}")
                continue

            try:
                pkl_data = load_pkl(s3, vid)
            except Exception as e:
                logger.warning(f"Skip video {vid}: failed to load PKL: {e}")
                continue

            # annotations per video
            try:
                ann = annotations[f"{vid}.mp4"]
                actions_timespans = ann['actions_timespans']
            except Exception:
                actions_timespans = {}

            for entry in grounding:
                track_id = entry.get('track_id')
                timespan = entry.get('timespan', [0, 0])
                if track_id is None:
                    continue
                start_s, end_s = float(timespan[0]), float(timespan[1])

                # find action class by timespan membership
                action_class = None
                for a, spans in actions_timespans.items():
                    if timespan in spans:
                        action_class = a
                        break
                if action_class is None:
                    # no class, skip
                    continue

                start_f, end_f = compute_action_frame_window(fps, total, start_s, end_s)

                # collect valid frames where track_id exists in PKL
                valid_frames: List[int] = []
                for fid, frame_data in pkl_data.items():
                    if fid < start_f or fid > end_f:
                        continue
                    if track_id in frame_data:
                        valid_frames.append(fid)

                valid_frames = sorted(valid_frames)

                key = make_key(vid, int(track_id), start_s, end_s)

                # Prepare brief description for examples
                desc = (
                    f"video={vid} track={track_id} class={action_class} "
                    f"time=[{start_s:.2f},{end_s:.2f}] fps={fps:.3f} "
                    f"frames=[{start_f},{end_f}] valid_count={len(valid_frames)}"
                )

                if len(valid_frames) == 0:
                    dropped_zero += 1
                    if len(examples_missing_all) < max_examples:
                        examples_missing_all.append(desc)
                    continue
                if len(valid_frames) < max(0, min_frames):
                    dropped_short += 1
                    continue

                # If not all frames in window have the track, record a partial example
                total_window = end_f - start_f + 1
                if len(valid_frames) < total_window and len(examples_partial) < max_examples:
                    # Sample a few missing frames for illustration
                    missing = []
                    # Only collect first few to keep line short
                    want = 5
                    present = set(valid_frames)
                    for f in range(start_f, min(end_f + 1, start_f + want * 3)):
                        if f not in present:
                            missing.append(f)
                        if len(missing) >= want:
                            break
                    examples_partial.append(desc + f" missing_sample={missing}")

                index[key] = {
                    'video_id': vid,
                    'track_id': int(track_id),
                    'action_start': float(start_s),
                    'action_end': float(end_s),
                    'start_frame': int(start_f),
                    'end_frame': int(end_f),
                    'fps': float(fps),
                    'valid_frames': valid_frames,
                    'action_class': action_class,
                }

                filtered_samples.append([vid, int(track_id), float(start_s), float(end_s), action_class])
                kept += 1
        finally:
            # Remove the cached video ASAP to free space
            if local_video:
                safe_remove(local_video)

    # Save outputs
    os.makedirs(out_dir, exist_ok=True)
    idx_path = os.path.join(out_dir, f'precomputed_index_{split}.pkl')
    fil_path = os.path.join(out_dir, f'filtered_samples_{split}.json')

    with open(idx_path, 'wb') as f:
        pickle.dump(index, f)
    with open(fil_path, 'w') as f:
        json.dump(filtered_samples, f)

    logger.info(f"Saved index to {idx_path} ({len(index)} entries)")
    logger.info(f"Saved filtered samples to {fil_path} ({len(filtered_samples)} entries)")
    logger.info(f"Kept={kept}, dropped_zero={dropped_zero}, dropped_short={dropped_short}")

    # Write issue example logs
    issue_path = os.path.join(out_dir, f'issues_{split}.txt')
    with open(issue_path, 'w') as fp:
        fp.write("Examples with NO frames for track within timespan (first up to 50):\n")
        for line in examples_missing_all:
            fp.write(line + "\n")
        fp.write("\nExamples with PARTIAL coverage (track not present in all frames) (first up to 50):\n")
        for line in examples_partial:
            fp.write(line + "\n")
    logger.info(f"Saved issue examples to {issue_path}")

    # Cleanup cache directory to free space (best-effort)
    try:
        for name in os.listdir(cache_dir):
            p = os.path.join(cache_dir, name)
            safe_remove(p)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description='Build precomputed frame index and filtered samples.')
    parser.add_argument('--splits', nargs='+', default=['train', 'val'], help='Splits to process')
    parser.add_argument('--subset', default='full', help='Restrict to subset for train (e.g., tiny)')
    parser.add_argument('--out_dir', default=os.path.dirname(os.path.abspath(__file__)), help='Output directory')
    parser.add_argument('--min_frames', type=int, default=0, help='Drop samples with fewer than this many valid frames')
    args = parser.parse_args()

    for split in args.splits:
        process_split(split=split, subset=args.subset, out_dir=args.out_dir, min_frames=args.min_frames)


if __name__ == '__main__':
    main()


