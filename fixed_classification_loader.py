"""
Fixed Action Classification Loader with Proper Sampling
"""
import os
import numpy as np
import json
import boto3
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.models as models
import torchvision.datasets as datasets
import torchvision.transforms.functional as F
import logging

# Set up logger
logger = logging.getLogger(__name__)
import pandas as pd
import cv2
import time
import random
import math
import shutil
import logging
import argparse
import sys
import datetime
import io
import pickle
from typing import Tuple, Optional, List
from dataclasses import dataclass
from pathlib import Path
from config import ClassificationConfig

# BoundingBox class for handling bbox operations
@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1

def _expand_box(box: BoundingBox, width: int, height: int) -> BoundingBox:
    """Expand raw box by 10% width and 10% height, then clip to image boundaries"""
    delta_x = int((box.width) * 0.10)
    delta_y = int((box.height) * 0.10)
    x1 = max(0, box.x1 - delta_x)
    y1 = max(0, box.y1 - delta_y)
    x2 = min(width, box.x2 + delta_x)
    y2 = min(height, box.y2 + delta_y)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

def compute_smoothed_boxes(tracks_data, track_id, alpha=0.15):
    """Compute smoothed bounding boxes for a track using exponential smoothing"""
    if track_id not in {
        track for frame_data in tracks_data.values() for track in frame_data
    }:
        return {}
    
    frame_ids = sorted(
        [int(fid) for fid, frame_data in tracks_data.items() if track_id in frame_data]
    )
    if not frame_ids:
        return {}
    
    smoothed = {}
    prev_box = None
    for frame_id in frame_ids:
        current_box = np.array(tracks_data[frame_id][track_id][0])
        if prev_box is None:
            smoothed[frame_id] = current_box
        else:
            smoothed[frame_id] = alpha * current_box + (1 - alpha) * prev_box
        prev_box = smoothed[frame_id]
    
    return smoothed

# S3 configuration
source_bucket = 'scalable-training-dataset'
output_bucket = 'veesion-data-analyses'
prefix_grounding = 'gemini_fine_tuning/32k/grounding_results/'
prefix_results = 'gemini_fine_tuning/32k/people_masks/'
prefix_videos = 'Simone_28_full/videos'
prefix_labels = 'sandbox/mohammed/labels/'
prefix_track_ids = 'sandbox/mohammed/track_ids/'

# Train/Val split directories
TRAIN_LABEL_DIR = 'sandbox/mohammed/labels/train/'
VAL_LABEL_DIR = 'sandbox/mohammed/labels/val/'

# Action class mapping
# Keep original mapping commented for later 9-class training
# action_ids = {
#     'Normal': 0,
#     'Dissimulation sac': 1,
#     'Dissimulation haut du corps': 2,
#     'geste bizarre': 3,
#     'Dissimulation bas du corps': 4,
#     'Prise en rafale': 5,
#     'Regards bizarres': 6,
#     'Consommation sur place': 7,
#     'Deblisterage': 8
# }

# Use current config's mapping (3-class for now)
action_ids = ClassificationConfig.ACTION_IDS

# Default transforms
default_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class FixedActionClassificationLoader(data.Dataset):
    """
    Fixed action classification loader with proper sampling implementation
    """
    
    def __init__(self, 
                 split: str = 'train',  # 'train' or 'val'
                 subset: str = 'full',  # 'tiny', 'small', 'medium', 'large', 'xlarge', 'full'
                 work_memory_length: int = 16,
                 work_memory_sample_rate: int = 1,
                 transform: Optional[transforms.Compose] = None,
                 cache_dir: str = "/tmp/video_cache",
                 max_cache_size: int = 10,
                 delete_cached_after_use: bool = False,
                 max_sample_retries: int = 1,
                 use_full_image: Optional[bool] = None):
        """
        Initialize the fixed action classification loader
        
        Args:
            split: 'train' or 'val'
            subset: Subset size for training ('tiny', 'small', 'medium', 'large', 'xlarge', 'full')
            work_memory_length: Length of work memory
            work_memory_sample_rate: Frame sampling rate
            transform: Image transforms
            cache_dir: Directory for caching videos
            max_cache_size: Maximum number of videos to cache
        """
        self.split = split
        self.subset = subset
        self.transform = transform or default_transforms
        self.work_memory_length = work_memory_length
        self.work_memory_sample_rate = work_memory_sample_rate
        self.cache_dir = cache_dir
        self.max_cache_size = max_cache_size
        self.delete_cached_after_use = delete_cached_after_use
        self.max_sample_retries = max_sample_retries
        self.video_cache = {}
        # If not specified, fall back to global config
        self.use_full_image = (
            ClassificationConfig.USE_FULL_IMAGE if use_full_image is None else use_full_image
        )
        
        # Phase 2 config (FPS normalization)
        self.use_temporal_normalization = getattr(ClassificationConfig, 'USE_TEMPORAL_NORMALIZATION', False)
        self.target_fps = getattr(ClassificationConfig, 'TARGET_FPS', 12)
        self.max_bbox_gap_frames = getattr(ClassificationConfig, 'MAX_BBOX_GAP_FRAMES', 15)
        self.interpolation_method = getattr(ClassificationConfig, 'INTERPOLATION_METHOD', 'linear')
        self.smooth_after_interpolation = getattr(ClassificationConfig, 'SMOOTH_AFTER_INTERPOLATION', True)
        self.smoothing_alpha = getattr(ClassificationConfig, 'SMOOTHING_ALPHA', 0.15)
        
        # Interpolation is ALWAYS required when using temporal normalization
        # (fixed FPS requires interpolating bboxes between detections)
        self.enable_bbox_interpolation = self.use_temporal_normalization
        
        self.base_dir = Path(__file__).resolve().parent
        self.precision_decimals = 3  # used for precomputed key formatting
        
        # Load split lookup
        self.split_lookup = self._load_split_lookup()
        
        # Load dataset (prefer precomputed filtered samples if available)
        self.dataset = []
        self.precomputed_index = None
        self._maybe_load_precomputed()
        if not self.dataset:
            self.load_labels()
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
    def _load_split_lookup(self):
        """Load split lookup from pickle file"""
        try:
            with open('/home/ec2-user/split_lookup.pkl', 'rb') as f:
                return pickle.load(f)
        except FileNotFoundError:
            logging.error("Split lookup file not found. Please run create_split_lookup.py first.")
            return {'train': [], 'val': []}

    def _precomputed_paths(self, split: str) -> Tuple[Path, Path]:
        """Get paths to precomputed files based on use_full_image mode and subset."""
        
        # Choose dataset variant based on training mode
        if self.use_full_image:
            # Full-frame mode: use temporally-clean dataset (no overlapping Normal)
            variant = 'fullframe'
            logger.info(f"Full-frame mode: loading {variant} variant (excludes overlapping Normal)")
        else:
            # Bbox mode: use all samples including hard negatives
            variant = 'bbox'
            logger.info(f"Bbox mode: loading {variant} variant (includes all Normal samples)")
        
        # Check if subset files exist in subsets directory (new structure)
        subsets_dir = self.base_dir / 'subsets' / variant
        subset_file = subsets_dir / f"filtered_samples_{split}_{self.subset}.json"
        
        if subset_file.exists():
            logger.info(f"Loading subset file: subsets/{variant}/filtered_samples_{split}_{self.subset}.json")
            # No precomputed index needed for subsets (already filtered)
            idx = self.base_dir / f"precomputed_index_{split}.pkl"  # Keep for compatibility
            return idx, subset_file
        
        # Fallback to merged files (old structure for backward compatibility)
        idx = self.base_dir / f"precomputed_index_{split}.pkl"
        flt = self.base_dir / f"filtered_samples_{split}_{variant}.json"
        
        if not flt.exists():
            logger.warning(f"Dataset variant _{variant} not found, falling back to filtered_samples_{split}.json")
            flt = self.base_dir / f"filtered_samples_{split}.json"
        
        return idx, flt

    def _maybe_load_precomputed(self) -> None:
        """Load precomputed index and filtered samples if present.
        Subset files are already pre-filtered, so no additional filtering needed.
        """
        try:
            idx_path, flt_path = self._precomputed_paths(self.split)
            
            # Load filtered samples (required)
            if not flt_path.exists():
                return
            with open(flt_path, 'r') as f:
                filtered_samples = json.load(f)
            
            # Load precomputed index if available (optional for subsets)
            if idx_path.exists():
                with open(idx_path, 'rb') as f:
                    self.precomputed_index = pickle.load(f)

            # Check if this is a subset file (already filtered)
            is_subset_file = 'subsets' in str(flt_path)
            
            # Only filter by video list if using old merged files (not subsets)
            if not is_subset_file and self.split == 'train':
                allowed_videos = set(self._get_video_list())
                filtered_samples = [s for s in filtered_samples if s[0] in allowed_videos]
                logger.info(f"Filtered to subset {self.subset}: {len(filtered_samples)} samples")

            # Ensure dataset matches expected format
            self.dataset = [
                [str(vid), int(tid), float(st), float(en), str(cls)]
                for (vid, tid, st, en, cls) in filtered_samples
            ]

            logging.info(
                f"Loaded dataset: samples={len(self.dataset)}, subset={self.subset}, split={self.split}"
            )
        except Exception as e:
            logging.warning(f"Failed loading precomputed files: {e}")
    
    def _get_video_list(self) -> List[str]:
        """
        Get list of videos for current split.
        Note: This is only used as a fallback if subset JSON files don't exist.
        The primary method loads directly from subset JSON files.
        """
        return list(self.split_lookup[self.split])
    
    def load_labels(self):
        """
        LEGACY FALLBACK: Load labels from train.json and match with grounding data.
        This is only called if subset JSON files don't exist (line 191-192).
        Primary loading happens via _maybe_load_precomputed() from subset JSON files.
        """
        try:
            # Load train.json from local file
            with open('/home/ec2-user/train.json', 'r') as f:
                train_data = json.load(f)
            
            # Get video list for current split/subset
            video_list = self._get_video_list()
            logging.info(f"Loading labels for {self.split} split, {self.subset} subset: {len(video_list)} videos")
            
            self.dataset = []
            
            for filename in video_list:
                try:
                    # Normalize filename: strip .mp4 if present to ensure consistency
                    base_name = filename[:-4] if str(filename).lower().endswith('.mp4') else filename
                    
                    # Get grounding data
                    s3 = boto3.client('s3')
                    grounding_key = os.path.join(prefix_grounding, base_name + '.mp4_results.json')
                    response = s3.get_object(Bucket=source_bucket, Key=grounding_key)
                    grounding_data = json.loads(response['Body'].read().decode('utf-8'))
                    
                    # Get annotation data from train.json
                    annotation_data = train_data[base_name + '.mp4']
                    
                    # Process each action in the grounding data
                    for i in range(len(grounding_data)):
                        track_id = grounding_data[i]['track_id']
                        action_start, action_end = grounding_data[i]['timespan'][0], grounding_data[i]['timespan'][1]
                        timespan = grounding_data[i]['timespan']
                        
                        # Skip if track_id is None
                        if track_id is None:
                            logger.debug(f"Skipping action {i} for {filename} - track_id is None")
                            continue
                        
                        # Match timespan with action class from train.json
                        actionstimespan = annotation_data['actions_timespans']
                        action_class = None
                        for action in actionstimespan.keys():
                            if timespan in actionstimespan[action]:
                                action_class = action
                                break
                        
                        if action_class:
                            # Store normalized filename (without .mp4) for consistency
                            self.dataset.append([base_name, track_id, action_start, action_end, action_class])
                            logger.debug(f"Added to dataset: {base_name} track {track_id} class {action_class}")
                            
                except Exception as e:
                    logging.warning(f"Error processing {filename}: {e}")
                    continue
                    
        except Exception as e:
            logging.error(f"Error loading labels: {e}")
            self.dataset = []
    
    def _get_cached_video(self, filename: str) -> Optional[str]:
        """Get cached video path if available"""
        base_name = filename[:-4] if str(filename).lower().endswith('.mp4') else filename
        cache_path = os.path.join(self.cache_dir, f"{base_name}.mp4")
        if os.path.exists(cache_path):
            return cache_path
        return None
    
    def _cache_video(self, filename: str) -> str:
        """Cache video to local storage"""
        base_name = filename[:-4] if str(filename).lower().endswith('.mp4') else filename
        cache_path = os.path.join(self.cache_dir, f"{base_name}.mp4")
        video_key = os.path.join(prefix_videos, base_name + '.mp4')
        
        try:
            s3 = boto3.client('s3')
            s3.download_file(source_bucket, video_key, cache_path)
            return cache_path
        except Exception as e:
            logging.error(f"Error caching video {filename}: {e}")
            raise

    def _remove_cached(self, filename: str) -> None:
        """Remove cached video file for a given filename if present."""
        try:
            base_name = filename[:-4] if str(filename).lower().endswith('.mp4') else filename
            cache_path = os.path.join(self.cache_dir, f"{base_name}.mp4")
            if os.path.exists(cache_path):
                os.remove(cache_path)
            # Remove from map if present
            if filename in self.video_cache:
                self.video_cache.pop(filename, None)
        except Exception:
            # Best-effort cleanup
            pass
    
    def _cleanup_cache(self) -> None:
        """Clean up old cached videos using access time for eviction (LRU-like)."""
        try:
            if len(self.video_cache) > self.max_cache_size:
                oldest_key = None
                oldest_path = None
                oldest_atime = None
                for fname, path in list(self.video_cache.items()):
                    try:
                        atime = os.path.getatime(path)
                    except Exception:
                        atime = float('-inf')
                    if oldest_atime is None or atime < oldest_atime:
                        oldest_atime = atime
                        oldest_key = fname
                        oldest_path = path
                if oldest_path and os.path.exists(oldest_path):
                    os.remove(oldest_path)
                if oldest_key in self.video_cache:
                    del self.video_cache[oldest_key]
        except Exception:
            # Best-effort cleanup only
            pass
    
    def segment_sampler(self, start, end, num_samples, sample_rate):
        """Sample segments uniformly - CORRECT VERSION matching original logic"""
        num_frames = end - start + 1
        
        logger.debug(f"segment_sampler: start={start}, end={end}, num_frames={num_frames}")
        logger.debug(f"segment_sampler: num_samples={num_samples}, sample_rate={sample_rate}")
        logger.debug(f"segment_sampler: num_samples * sample_rate={num_samples * sample_rate}")
        
        if num_frames <= 0:
            # If no frames available, return empty array
            logger.debug("segment_sampler: num_frames <= 0, returning empty array")
            return np.array([]).astype(np.int32)
        
        if num_frames < num_samples:
            # If we have fewer frames than needed, use all available frames
            logger.debug("segment_sampler: num_frames < num_samples, using linspace")
            indices = np.linspace(start, end, num_frames).astype(np.int32)
        else:
            if num_frames >= num_samples * sample_rate:
                # Random start within the valid range
                rand_range = num_frames - num_samples * sample_rate
                logger.debug(f"segment_sampler: rand_range={rand_range}")
                tsart = np.random.randint(0, rand_range)
                indices = np.arange(tsart, tsart + num_samples * sample_rate, sample_rate)
            else:
                # Not enough frames for full sampling, use all available
                logger.debug("segment_sampler: not enough frames for full sampling")
                tsart = 0
                indices = np.linspace(tsart, end, num_frames).astype(np.int32)
        
        logger.debug(f"segment_sampler: returning {len(indices)} indices")
        return np.sort(indices).astype(np.int32)
    
    def _interpolate_bbox(self, pkl_data: dict, track_id: int, target_frame: int, video_fps: float) -> Optional[np.ndarray]:
        """
        Linearly interpolate bbox at target_frame using nearest PKL entries.
        
        Args:
            pkl_data: Dict[frame_id -> {track_id -> (bbox, conf, class)}]
            track_id: Target track ID
            target_frame: Frame index to interpolate at
            video_fps: Video FPS (for logging)
        
        Returns:
            bbox as [x1, y1, x2, y2] or None if gap too large
        """
        max_gap = self.max_bbox_gap_frames
        
        # Get frames where track exists
        frames_with_track = sorted([f for f in pkl_data if track_id in pkl_data[f]])
        
        if not frames_with_track:
            return None
        
        # Exact match
        if target_frame in frames_with_track:
            bbox, _, _ = pkl_data[target_frame][track_id]
            return np.array(bbox)
        
        # Find bracketing frames
        lower = [f for f in frames_with_track if f <= target_frame]
        upper = [f for f in frames_with_track if f > target_frame]
        
        # Out of range → nearest neighbor fallback
        if not lower or not upper:
            nearest = min(frames_with_track, key=lambda f: abs(f - target_frame))
            gap = abs(nearest - target_frame)
            if gap > max_gap:
                logger.debug(f"Frame {target_frame} too far from nearest ({gap} > {max_gap})")
                return None
            bbox, _, _ = pkl_data[nearest][track_id]
            return np.array(bbox)
        
        f1, f2 = lower[-1], upper[0]
        gap = f2 - f1
        
        # Gap too large → nearest neighbor
        if gap > max_gap:
            nearest = f1 if (target_frame - f1) < (f2 - target_frame) else f2
            bbox, _, _ = pkl_data[nearest][track_id]
            logger.debug(f"Gap {gap} > {max_gap}, using nearest frame {nearest}")
            return np.array(bbox)
        
        # Linear interpolation
        if self.interpolation_method == 'linear':
            bbox1 = np.array(pkl_data[f1][track_id][0])
            bbox2 = np.array(pkl_data[f2][track_id][0])
            alpha = (target_frame - f1) / (f2 - f1)
            bbox_interp = bbox1 * (1 - alpha) + bbox2 * alpha
            return bbox_interp.astype(int)
        else:  # nearest
            nearest = f1 if (target_frame - f1) < (f2 - target_frame) else f2
            bbox, _, _ = pkl_data[nearest][track_id]
            return np.array(bbox)
    
    def _smooth_interpolated_bboxes(self, bboxes: List[np.ndarray]) -> List[np.ndarray]:
        """
        Apply exponential smoothing to interpolated bboxes.
        
        Args:
            bboxes: List of bbox arrays [x1, y1, x2, y2]
        
        Returns:
            Smoothed bboxes
        """
        if not bboxes or not self.smooth_after_interpolation:
            return bboxes
        
        alpha = self.smoothing_alpha
        smoothed = [bboxes[0]]  # First bbox unchanged
        
        for i in range(1, len(bboxes)):
            # Exponential smoothing
            smoothed_bbox = alpha * bboxes[i] + (1 - alpha) * smoothed[-1]
            smoothed.append(smoothed_bbox.astype(int))
        
        return smoothed
    
    def get_cropped_frames(self, filename, track_id, action_start, action_end):
        """
        FIXED: Get cropped frames with proper sampling
        """
        # Check cache first
        cached_path = self._get_cached_video(filename)
        if cached_path is None:
            cached_path = self._cache_video(filename)
            # Track in cache map before cleanup; cleanup uses file access times
            self.video_cache[filename] = cached_path
            self._cleanup_cache()
        
        try:
            # Prefer FFmpeg backend for robustness; fallback to default if unavailable
            os.environ.setdefault('OPENCV_VIDEOIO_PRIORITY_PLUGINS', 'FFMPEG')
            try:
                cap = cv2.VideoCapture(cached_path, cv2.CAP_FFMPEG)
            except Exception:
                cap = cv2.VideoCapture(cached_path)
            if not cap.isOpened():
                logger.debug(f"Failed to open video: {cached_path}")
                raise ValueError(f"Failed to open video: {cached_path}")
                
            fps = cap.get(cv2.CAP_PROP_FPS)
            video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            action_start_frame = int(max(0, action_start * max(fps, 1)))
            action_end_frame = int(max(0, action_end * max(fps, 1)))
            
            logger.debug(f"Video opened - FPS: {fps}, Total frames: {video_total_frames}")
            logger.debug(f"Action time: {action_start}s to {action_end}s")
            logger.debug(f"Action frames: {action_start_frame} to {action_end_frame}")
            
            # Branch: full-frame sampling either for Normal samples (track_id < 0) or if forced via flag
            if self.use_full_image or track_id is None or int(track_id) < 0:
                start_f = max(0, min(action_start_frame, max(0, video_total_frames - 1)))
                end_f = max(0, min(action_end_frame, max(0, video_total_frames - 1)))
                if end_f <= start_f:
                    # fall back to sampling across the whole video
                    start_f = 0
                    end_f = max(0, video_total_frames - 1)

                # Uniformly sample absolute frame indices within [start_f, end_f]
                if end_f > start_f:
                    positions = np.linspace(start_f, end_f, num=self.work_memory_length).astype(np.int32)
                else:
                    positions = np.array([start_f] * self.work_memory_length, dtype=np.int32)

                frames = []
                frames_dict = {}
                sorted_indices = sorted(set(int(i) for i in positions.tolist()))
                if len(sorted_indices) > 0:
                    first_target = sorted_indices[0]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, first_target)
                    current_pos = first_target
                    for target_idx in sorted_indices:
                        while current_pos < target_idx:
                            cap.grab()
                            current_pos += 1
                        ret, frame = cap.read()
                        current_pos += 1
                        if not ret:
                            logger.debug(f"Failed to read frame {target_idx} for normal sample")
                            continue
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame_tensor = self.transform(frame)
                        frames_dict[target_idx] = frame_tensor

                for frame_idx in positions:
                    fi = int(frame_idx)
                    if fi in frames_dict:
                        frames.append(frames_dict[fi])

                if not frames and self.max_sample_retries > 0 and end_f > start_f:
                    # Retry with randomly jittered positions within the window
                    for _ in range(self.max_sample_retries):
                        frames = []
                        frames_dict = {}
                        jitter = np.sort(np.random.randint(start_f, end_f + 1, size=self.work_memory_length).astype(np.int32))
                        if len(jitter) > 0:
                            first_target = int(jitter[0])
                            cap.set(cv2.CAP_PROP_POS_FRAMES, first_target)
                            current_pos = first_target
                            for target_idx in jitter:
                                while current_pos < target_idx:
                                    cap.grab()
                                    current_pos += 1
                                ret, frame = cap.read()
                                current_pos += 1
                                if not ret:
                                    continue
                                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                frame_tensor = self.transform(frame)
                                frames.append(frame_tensor)
                        if frames:
                            break
                if not frames:
                    # Give up and signal caller to skip sample
                    raise ValueError(f"Failed to load any frames (normal) for {filename} in [{start_f},{end_f}]")

                if len(frames) < self.work_memory_length:
                    last_frame = frames[-1]
                    while len(frames) < self.work_memory_length:
                        frames.append(last_frame)
                elif len(frames) > self.work_memory_length:
                    frames = frames[:self.work_memory_length]

                ret_tensor = torch.stack(frames)
                return ret_tensor

            # Get PKL data
            # Normalize filename: strip .mp4 if present to ensure consistency
            base_name = filename[:-4] if str(filename).lower().endswith('.mp4') else filename
            s3 = boto3.client('s3')
            pkl_key = os.path.join(prefix_results, base_name + '.pkl')
            response = s3.get_object(Bucket=source_bucket, Key=pkl_key)
            pkl_data = pickle.loads(response['Body'].read())
            
            # === NEW: Temporal normalization (Phase 2) ===
            work_indices = None
            work_bboxes = None  # Pre-computed interpolated bboxes
            use_interpolation = False
            
            if self.use_temporal_normalization:
                # Hybrid approach: normalize camera FPS, then fit to work memory
                duration = action_end - action_start
                
                # Stage 1: Sample at fixed target FPS to normalize source video FPS
                # This removes camera-specific FPS signatures (15fps vs 25fps vs 30fps)
                frame_interval = 1.0 / self.target_fps  # e.g., 0.0833s for 12 fps
                all_timestamps = np.arange(action_start, action_end, frame_interval)
                
                # Handle edge case: ensure we get at least the start timestamp
                if len(all_timestamps) == 0:
                    all_timestamps = np.array([action_start])
                
                # Stage 2: Fit to work memory while preserving full action temporal span
                if len(all_timestamps) > self.work_memory_length:
                    # Downsample uniformly across the normalized timestamps
                    positions = np.linspace(0, len(all_timestamps)-1, self.work_memory_length).astype(int)
                    target_timestamps = all_timestamps[positions]
                    logger.debug(f"Temporal norm: {len(all_timestamps)} frames @ {self.target_fps}fps → {self.work_memory_length} frames (downsampled)")
                elif len(all_timestamps) < self.work_memory_length:
                    # Pad short actions by repeating last timestamp
                    target_timestamps = np.pad(all_timestamps, (0, self.work_memory_length - len(all_timestamps)), 
                                               mode='edge')
                    logger.debug(f"Temporal norm: Padded {len(all_timestamps)} → {self.work_memory_length} frames")
                else:
                    target_timestamps = all_timestamps
                    logger.debug(f"Temporal norm: {len(all_timestamps)} frames @ {self.target_fps}fps (exact fit)")
                
                # Map timestamps to actual frame indices using video's native FPS
                work_indices = np.array([int(t * fps) for t in target_timestamps], dtype=np.int32)
                
                # ALWAYS interpolate bboxes when using fixed FPS
                # (Required because fixed FPS frames may not have detections)
                use_interpolation = True
                work_bboxes = []
                for frame_idx in work_indices:
                    bbox = self._interpolate_bbox(pkl_data, track_id, int(frame_idx), fps)
                    work_bboxes.append(bbox)
                
                # Optional: smooth interpolated bboxes
                if self.smooth_after_interpolation:
                    valid_bboxes = [b for b in work_bboxes if b is not None]
                    if valid_bboxes:
                        smoothed = self._smooth_interpolated_bboxes(valid_bboxes)
                        # Map back to original indices (preserving None entries)
                        smooth_idx = 0
                        for i in range(len(work_bboxes)):
                            if work_bboxes[i] is not None:
                                work_bboxes[i] = smoothed[smooth_idx]
                                smooth_idx += 1
                
                # Validation logging
                logger.debug(f"Video native FPS: {fps:.2f}")
                logger.debug(f"Normalized to {self.target_fps} fps → {len(all_timestamps)} timestamps")
                logger.debug(f"Final work memory: {len(work_indices)} frames")
                if len(work_indices) > 1:
                    avg_frame_spacing = np.diff(work_indices).mean()
                    effective_fps = fps / avg_frame_spacing if avg_frame_spacing > 0 else 0
                    logger.debug(f"Avg frame spacing: {avg_frame_spacing:.2f} frames → {effective_fps:.2f} effective fps")
                logger.debug(f"Interpolated {len([b for b in work_bboxes if b is not None])}/{len(work_bboxes)} bboxes")
            
            # === Original logic (Phase 1 or fallback) ===
            elif self.precomputed_index is not None:
                key = f"{filename}|{int(track_id)}|{float(action_start):.{self.precision_decimals}f}|{float(action_end):.{self.precision_decimals}f}"
                if key in self.precomputed_index:
                    valid_frames = self.precomputed_index[key].get('valid_frames', [])
                    if len(valid_frames) >= self.work_memory_length:
                        positions = np.linspace(0, len(valid_frames) - 1, self.work_memory_length).astype(np.int32)
                        work_indices = np.array([valid_frames[pos] for pos in positions], dtype=np.int32)
                    else:
                        work_indices = np.array(valid_frames, dtype=np.int32)
                    logger.debug(f"work_indices (from precomputed)={work_indices}")

            # Fallback: build list of valid frame indices within the action window that contain the target track
            if work_indices is None or len(work_indices) == 0:
                valid_indices = []
                for fid, frame_data in pkl_data.items():
                    try:
                        frame_id = int(fid)
                    except Exception:
                        continue
                    if frame_id < action_start_frame or frame_id > action_end_frame:
                        continue
                    if track_id in frame_data:
                        valid_indices.append(frame_id)

                valid_indices = sorted(valid_indices)
                logger.debug(f"Found {len(valid_indices)} valid frames with track {track_id} in window [{action_start_frame},{action_end_frame}]")

                if len(valid_indices) == 0:
                    # No frames with desired track in the time window
                    msg = (
                        f"No frames with track {track_id} between frames "
                        f"{action_start_frame}-{action_end_frame} for {filename}"
                    )
                    logging.error(msg)
                    raise ValueError(msg)

                # Uniformly sample over the valid indices by position to preserve temporal coverage
                if len(valid_indices) >= self.work_memory_length:
                    positions = np.linspace(0, len(valid_indices) - 1, self.work_memory_length).astype(np.int32)
                    work_indices = np.array([valid_indices[pos] for pos in positions], dtype=np.int32)
                else:
                    work_indices = np.array(valid_indices, dtype=np.int32)

                logger.debug(f"work_indices (sampled from valid)={work_indices}")
            
            # Apply smoothing to bboxes before processing frames
            smoothed_boxes = compute_smoothed_boxes(pkl_data, track_id, alpha=0.15)
            
            frames = []
            # Sequential decode to avoid frequent decoder re-inits
            frames_dict = {}
            sorted_indices = sorted(set(int(i) for i in (work_indices.tolist() if hasattr(work_indices, 'tolist') else list(work_indices))))
            if len(sorted_indices) > 0:
                first_target = sorted_indices[0]
                cap.set(cv2.CAP_PROP_POS_FRAMES, first_target)
                first_target = sorted_indices[0]
                cap.set(cv2.CAP_PROP_POS_FRAMES, first_target)
                current_pos = first_target
                for idx, target_idx in enumerate(sorted_indices):
                    # Advance sequentially to the target frame
                    while current_pos < target_idx:
                        cap.grab()
                        current_pos += 1
                    ret, frame = cap.read()
                    current_pos += 1
                    if not ret:
                        logger.debug(f"Failed to read frame {target_idx}")
                        continue
                    
                    # === NEW: Get bbox (interpolated or original) ===
                    bbox = None
                    
                    if use_interpolation and work_bboxes is not None:
                        # Use pre-interpolated bbox
                        bbox = work_bboxes[idx]
                        if bbox is None:
                            logger.debug(f"Interpolation failed for frame {target_idx}, skipping")
                            continue
                        logger.debug(f"Using interpolated bbox for frame {target_idx}")
                    else:
                        # Original logic: PKL lookup with smoothing
                        if target_idx not in pkl_data:
                            logger.debug(f"Frame {target_idx} not found in PKL data")
                            continue
                        if track_id not in pkl_data[target_idx]:
                            logger.debug(f"Track {track_id} not found in frame {target_idx}")
                            continue
                        
                        # Get bbox (smoothed preferred)
                        if target_idx in smoothed_boxes:
                            bbox = smoothed_boxes[target_idx]
                            logger.debug(f"Using smoothed bbox for frame {target_idx}")
                        else:
                            bbox, confidence, class_id = pkl_data[target_idx][track_id]
                            bbox = np.array(bbox)
                            logger.debug(f"Using original bbox for frame {target_idx}")
                    original_box = BoundingBox(x1=int(bbox[0]), y1=int(bbox[1]), x2=int(bbox[2]), y2=int(bbox[3]))
                    expanded_box = _expand_box(original_box, frame.shape[1], frame.shape[0])
                    if not frames_dict:  # log first only
                        logger.debug(f"Original bbox: ({original_box.x1},{original_box.y1},{original_box.x2},{original_box.y2})")
                        logger.debug(f"Expanded bbox: ({expanded_box.x1},{expanded_box.y1},{expanded_box.x2},{expanded_box.y2})")
                        logger.debug(f"Frame shape: {frame.shape}")
                        logger.debug(f"Bbox within bounds: {expanded_box.x1 >= 0 and expanded_box.y1 >= 0 and expanded_box.x2 <= frame.shape[1] and expanded_box.y2 <= frame.shape[0]}")
                    if (expanded_box.x1 >= 0 and expanded_box.y1 >= 0 and 
                        expanded_box.x2 <= frame.shape[1] and expanded_box.y2 <= frame.shape[0]):
                        frame_cropped = frame[expanded_box.y1:expanded_box.y2, expanded_box.x1:expanded_box.x2]
                        if frame_cropped.size > 0:
                            frame_cropped = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
                            frame_tensor = self.transform(frame_cropped)
                            frames_dict[target_idx] = frame_tensor
                            logger.debug(f"Successfully processed frame {target_idx}")
                        else:
                            logger.debug(f"Invalid crop for frame {target_idx}")
                    else:
                        logger.debug(f"Bbox out of bounds for frame {target_idx}")
            # Assemble frames back in original requested order
            for frame_idx in work_indices:
                fi = int(frame_idx)
                if fi in frames_dict:
                    frames.append(frames_dict[fi])
            
            if not frames and self.max_sample_retries > 0:
                # Retry by sub-sampling different valid indices order
                for _ in range(self.max_sample_retries):
                    frames = []
                    frames_dict = {}
                    alt = np.array(sorted(set(int(i) for i in (work_indices.tolist() if hasattr(work_indices, 'tolist') else list(work_indices)))))
                    if len(alt) == 0:
                        break
                    # Randomly select up to work_memory_length indices
                    if len(alt) > self.work_memory_length:
                        pick = np.sort(np.random.choice(alt, size=self.work_memory_length, replace=False))
                    else:
                        pick = alt
                    first_target = int(pick[0])
                    cap.set(cv2.CAP_PROP_POS_FRAMES, first_target)
                    current_pos = first_target
                    for target_idx in pick:
                        while current_pos < target_idx:
                            cap.grab()
                            current_pos += 1
                        ret, frame = cap.read()
                        current_pos += 1
                        if not ret:
                            continue
                        if target_idx not in pkl_data or track_id not in pkl_data[target_idx]:
                            continue
                        if target_idx in smoothed_boxes:
                            bbox = smoothed_boxes[target_idx]
                        else:
                            bbox, confidence, class_id = pkl_data[target_idx][track_id]
                            bbox = np.array(bbox)
                        original_box = BoundingBox(x1=int(bbox[0]), y1=int(bbox[1]), x2=int(bbox[2]), y2=int(bbox[3]))
                        expanded_box = _expand_box(original_box, frame.shape[1], frame.shape[0])
                        if (expanded_box.x1 >= 0 and expanded_box.y1 >= 0 and 
                            expanded_box.x2 <= frame.shape[1] and expanded_box.y2 <= frame.shape[0]):
                            frame_cropped = frame[expanded_box.y1:expanded_box.y2, expanded_box.x1:expanded_box.x2]
                            if frame_cropped.size > 0:
                                frame_cropped = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
                                frame_tensor = self.transform(frame_cropped)
                                frames.append(frame_tensor)
                    if frames:
                        break
            if not frames:
                logger.error(f"No frames loaded for {filename} track {track_id}")
                logger.debug(f"work_indices length: {len(work_indices)}")
                logger.debug(f"work_indices: {work_indices}")
                logger.debug(f"action_start: {action_start}, action_end: {action_end}")
                logger.debug(f"video_fps: {fps}, video_total_frames: {video_total_frames}")
                # Signal caller to skip this sample
                raise ValueError(f"Failed to load any frames for {filename} track {track_id}")
            
            # FIXED: Ensure we have exactly work_memory_length frames by repeating if needed
            if len(frames) < self.work_memory_length:
                # Pad with the last frame if we don't have enough frames
                last_frame = frames[-1] if frames else torch.zeros(3, 224, 224)
                while len(frames) < self.work_memory_length:
                    frames.append(last_frame)
                logger.debug(f"Padded to {len(frames)} frames by repeating last frame")
            elif len(frames) > self.work_memory_length:
                # Take only the first work_memory_length frames
                frames = frames[:self.work_memory_length]
                logger.debug(f"Truncated to {len(frames)} frames")
                
            ret_tensor = torch.stack(frames)
            return ret_tensor
            
        except Exception as e:
            # Clarify whether we were in full-image or cropped mode for this sample
            mode = 'cropped'
            try:
                if self.use_full_image or track_id is None or int(track_id) < 0:
                    mode = 'full-image'
            except Exception:
                pass
            logging.error(f"Error getting {mode} frames for {filename}: {e}")
            raise
        finally:
            try:
                if 'cap' in locals():
                    cap.release()
            except Exception:
                pass
            if self.delete_cached_after_use:
                self._remove_cached(filename)

    def __getitem__(self, index):
        """Get item from dataset"""
        try:
            session, track_id, action_start, action_end, action_class = self.dataset[index]
            frames = self.get_cropped_frames(
                session, track_id, action_start, action_end
            )
            target = action_ids[action_class]
            return frames, target
            
        except Exception as e:
            logging.error(f"Error getting item {index}: {e}")
            # Skip this sample by fetching the next valid one if available
            next_index = index + 1
            if next_index < len(self.dataset):
                try:
                    session, track_id, action_start, action_end, action_class = self.dataset[next_index]
                    frames = self.get_cropped_frames(session, track_id, action_start, action_end)
                    target = action_ids[action_class]
                    return frames, target
                except Exception:
                    pass
            # As a last resort, re-raise to let DataLoader handle the failure
            raise

    def __len__(self):
        """Get dataset length"""
        return len(self.dataset)
    
    def get_dataset_info(self) -> dict:
        """Get information about the current dataset"""
        return {
            'split': self.split,
            'subset': self.subset,
            'total_samples': len(self.dataset),
            'unique_videos': len(set(item[0] for item in self.dataset)),
            'work_memory_length': self.work_memory_length,
            'work_memory_sample_rate': self.work_memory_sample_rate
        }
    
    def cleanup(self) -> None:
        """Clean up cached files"""
        if hasattr(self, 'video_cache'):
            for cached_path in self.video_cache.values():
                if os.path.exists(cached_path):
                    os.remove(cached_path)
            self.video_cache.clear()
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.cleanup()

# Example usage and testing
if __name__ == "__main__":
    # Test the fixed loader
    print("Testing fixed action classification loader...")
    
    loader = FixedActionClassificationLoader(
        split='train',
        subset='tiny'
    )
    
    print(f"Dataset info: {loader.get_dataset_info()}")
    print(f"Total samples: {len(loader)}")
    
    # Test a few samples
    for i in range(min(3, len(loader))):
        try:
            frames, target = loader[i]
            print(f"Sample {i}: frames shape {frames.shape}, target {target}")
        except Exception as e:
            print(f"Error with sample {i}: {e}")
    
    loader.cleanup()
    print("Test completed!")
