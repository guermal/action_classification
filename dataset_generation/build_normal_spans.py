"""
Build Normal spans from PKL tracks - Phase 1: Multi-Track Normal Mining

This script mines Normal samples from multiple sources:
1. Empty-grounding videos (videos with no annotated actions)
2. Action videos with multiple tracks (non-grounded track_ids - bystanders)
3. Temporal gaps in action videos (before/after actions)

The script generates Normal spans with quality filtering and creates
metadata for two-variant dataset generation (bbox-safe vs full-frame-safe).

Usage:
    python build_normal_spans.py --splits train val [--out_dir ./]
"""

import os
import sys
import json
import pickle
import argparse
import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
import numpy as np
import boto3
import cv2
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from action_classification.config import ClassificationConfig as Config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NormalSpanBuilder:
    """Build Normal spans from PKL tracks with multi-source strategy."""
    
    def __init__(self, split: str = 'train'):
        self.split = split
        self.s3_client = boto3.client('s3')
        
        # Load configuration
        self.source_bucket = Config.SOURCE_BUCKET
        self.output_bucket = Config.OUTPUT_BUCKET
        self.prefix_grounding = Config.PREFIX_GROUNDING
        self.prefix_results = Config.PREFIX_RESULTS
        self.prefix_labels = Config.PREFIX_LABELS
        self.prefix_videos = Config.PREFIX_VIDEOS
        
        # Cache for FPS values
        self.fps_cache = {}
        
        # Phase 1 config parameters
        self.gap_threshold_sec = Config.GAP_THRESHOLD_SEC
        self.min_span_duration = Config.MIN_SPAN_DURATION
        self.max_span_duration = Config.MAX_SPAN_DURATION
        self.allow_temporal_overlap = Config.ALLOW_TEMPORAL_OVERLAP
        self.exclude_action_track_ids = Config.EXCLUDE_ACTION_TRACK_IDS
        self.temporal_margin_action_track = Config.TEMPORAL_MARGIN_ACTION_TRACK
        self.allow_bystander_full_overlap = Config.ALLOW_BYSTANDER_FULL_OVERLAP
        self.min_spatial_separation = Config.MIN_SPATIAL_SEPARATION
        
        # Quality filters
        self.min_valid_frames = Config.MIN_VALID_FRAMES
        self.frame_coverage_ratio = Config.FRAME_COVERAGE_RATIO
        self.min_bbox_area = Config.MIN_BBOX_AREA
        self.max_bbox_aspect_ratio = Config.MAX_BBOX_ASPECT_RATIO
        self.bbox_stability_threshold = Config.BBOX_STABILITY_THRESHOLD
        self.bbox_jump_threshold = Config.BBOX_JUMP_THRESHOLD
        
        # Quotas
        self.max_spans_per_track = Config.MAX_SPANS_PER_TRACK
        self.max_normal_per_video = Config.MAX_NORMAL_PER_VIDEO
        self.max_bystanders_per_action = Config.MAX_BYSTANDERS_PER_ACTION
        self.span_sampling_strategy = Config.SPAN_SAMPLING_STRATEGY
        
        # Prioritization
        self.normal_source_priorities = Config.NORMAL_SOURCE_PRIORITIES
        self.bystander_before_window = Config.BYSTANDER_BEFORE_WINDOW
        self.bystander_after_window = Config.BYSTANDER_AFTER_WINDOW
        self.full_frame_safety_margin = Config.FULL_FRAME_SAFETY_MARGIN
        
        # Stats tracking
        self.stats = {
            'total_videos': 0,
            'videos_with_normal': 0,
            'total_spans_generated': 0,
            'spans_by_source': defaultdict(int),
            'spans_filtered_quality': 0,
            'spans_filtered_duration': 0,
            'spans_filtered_quota': 0,
        }
        
        logger.info(f"Initialized NormalSpanBuilder for split={split}")
        logger.info(f"Config: gap_threshold={self.gap_threshold_sec}s, "
                   f"min_duration={self.min_span_duration}s, "
                   f"max_duration={self.max_span_duration}s")
        logger.info(f"Allow temporal overlap: {self.allow_temporal_overlap}")
    
    def load_all_videos_with_grounding(self) -> List[str]:
        """
        Load ALL videos with grounding files from S3.
        
        We process ALL videos regardless of current split - the split assignment
        will happen later in the merge step to maintain proper ratios.
        """
        try:
            logger.info(f"Listing all grounding files from S3 bucket={self.source_bucket}, prefix={self.prefix_grounding}...")
            
            paginator = self.s3_client.get_paginator('list_objects_v2')
            pages = paginator.paginate(
                Bucket=self.source_bucket,
                Prefix=self.prefix_grounding
            )
            
            all_videos = []
            for page in pages:
                if 'Contents' not in page:
                    continue
                for obj in page['Contents']:
                    key = obj['Key']
                    # Extract video_id from key: action_grounding/video_id_results.json
                    if key.endswith('_results.json'):
                        video_id = key.replace(self.prefix_grounding, '').replace('_results.json', '')
                        all_videos.append(video_id)
            
            logger.info(f"Found {len(all_videos)} total videos with grounding files on S3")
            return all_videos
            
        except Exception as e:
            logger.error(f"Failed to load grounding file list: {e}")
            raise
    
    def load_annotations(self) -> Dict:
        """Load action annotations (train.json)."""
        try:
            # Try local file first
            local_paths = [
                os.path.join(os.path.dirname(__file__), Config.ANNOTATION_FILE),
                os.path.join(os.path.dirname(os.path.dirname(__file__)), Config.ANNOTATION_FILE),
                os.path.join('/home/ec2-user', Config.ANNOTATION_FILE)
            ]
            
            for local_path in local_paths:
                if os.path.exists(local_path):
                    with open(local_path, 'r') as f:
                        annotations = json.load(f)
                    logger.info(f"Loaded annotations for {len(annotations)} videos from {local_path}")
                    return annotations
            
            # Fallback: try S3
            annotation_key = f"{self.prefix_labels}{Config.ANNOTATION_FILE}"
            response = self.s3_client.get_object(Bucket=self.output_bucket, Key=annotation_key)
            annotations = json.loads(response['Body'].read())
            logger.info(f"Loaded annotations for {len(annotations)} videos from S3")
            return annotations
        except Exception as e:
            logger.error(f"Failed to load annotations: {e}")
            raise
    
    def load_grounding(self, video_id: str) -> List[Dict]:
        """Load grounding results for a video."""
        try:
            grounding_key = f"{self.prefix_grounding}{video_id}_results.json"
            response = self.s3_client.get_object(Bucket=self.source_bucket, Key=grounding_key)
            grounding = json.loads(response['Body'].read())
            return grounding
        except self.s3_client.exceptions.NoSuchKey:
            # Empty grounding (no actions)
            return []
        except Exception as e:
            logger.warning(f"Failed to load grounding for {video_id}: {e}")
            return []
    
    def load_pkl_data(self, video_id: str) -> Dict:
        """
        Load PKL data (people masks) for a video.
        
        Note: video_id comes from grounding files and includes .mp4 extension,
        but PKL files don't have .mp4 in their names, so we need to strip it.
        """
        try:
            # Remove .mp4 extension if present before adding .pkl
            video_base = video_id.replace('.mp4', '')
            pkl_key = f"{self.prefix_results}{video_base}.pkl"
            response = self.s3_client.get_object(Bucket=self.source_bucket, Key=pkl_key)
            pkl_data = pickle.loads(response['Body'].read())
            return pkl_data
        except Exception as e:
            logger.warning(f"Failed to load PKL for {video_id}: {e}")
            return {}
    
    def get_video_fps(self, video_id: str) -> float:
        """
        Get actual FPS from video file using cv2.
        
        Downloads video temporarily, extracts FPS, then deletes it immediately.
        Results are cached to avoid re-downloading.
        """
        # Check cache first
        if video_id in self.fps_cache:
            return self.fps_cache[video_id]
        
        temp_video_path = None
        try:
            # Download video to temporary file
            video_key = f"{self.prefix_videos}/{video_id}"
            temp_video_path = tempfile.mktemp(suffix='.mp4')
            
            self.s3_client.download_file(self.source_bucket, video_key, temp_video_path)
            
            # Get FPS using cv2
            cap = cv2.VideoCapture(temp_video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            
            # Fallback to 30 if FPS is invalid
            if fps <= 0 or fps > 120:
                logger.warning(f"Invalid FPS {fps} for {video_id}, using default 30")
                fps = 30.0
            
            # Cache the result
            self.fps_cache[video_id] = fps
            
            return fps
            
        except Exception as e:
            logger.warning(f"Failed to get FPS for {video_id}: {e}, using default 30")
            # Cache the default value to avoid retry
            self.fps_cache[video_id] = 30.0
            return 30.0
        finally:
            # Always delete temp file
            if temp_video_path and os.path.exists(temp_video_path):
                try:
                    os.remove(temp_video_path)
                except Exception as e:
                    logger.warning(f"Failed to delete temp video {temp_video_path}: {e}")
    
    def extract_track_timespans(self, pkl_data: Dict, fps: float) -> Dict[int, List[Tuple[float, float]]]:
        """Extract continuous timespans for each track_id from PKL data."""
        track_frames = defaultdict(list)
        
        # Group frames by track_id
        for frame_idx, tracks in pkl_data.items():
            for track_id in tracks.keys():
                track_frames[track_id].append(frame_idx)
        
        # Build continuous spans for each track
        track_timespans = {}
        for track_id, frames in track_frames.items():
            frames = sorted(frames)
            spans = []
            
            current_span = [frames[0]]
            for i in range(1, len(frames)):
                gap_frames = frames[i] - frames[i-1]
                gap_sec = gap_frames / fps
                
                if gap_sec <= self.gap_threshold_sec:
                    current_span.append(frames[i])
                else:
                    # End current span, start new one
                    if len(current_span) >= self.min_valid_frames:
                        start_sec = current_span[0] / fps
                        end_sec = current_span[-1] / fps
                        duration = end_sec - start_sec
                        
                        if self.min_span_duration <= duration <= self.max_span_duration:
                            spans.append((start_sec, end_sec))
                    
                    current_span = [frames[i]]
            
            # Add last span
            if len(current_span) >= self.min_valid_frames:
                start_sec = current_span[0] / fps
                end_sec = current_span[-1] / fps
                duration = end_sec - start_sec
                
                if self.min_span_duration <= duration <= self.max_span_duration:
                    spans.append((start_sec, end_sec))
            
            if spans:
                track_timespans[track_id] = spans
        
        return track_timespans
    
    def get_action_timespans(self, video_id: str, annotations: Dict, grounding: List[Dict]) -> List[Dict]:
        """Extract all action timespans for a video."""
        action_timespans = []
        
        if video_id not in annotations:
            return action_timespans
        
        video_data = annotations[video_id]
        
        # Get action timespans from annotations
        if 'actions_timespans' in video_data:
            for action_class, timespans in video_data['actions_timespans'].items():
                if action_class == 'Normal':
                    continue
                
                for timespan in timespans:
                    action_timespans.append({
                        'class': action_class,
                        'start': timespan[0],
                        'end': timespan[1],
                        'track_ids': set()  # Will be populated from grounding
                    })
        
        # Match with grounding to get track_ids
        for grounding_entry in grounding:
            track_id = grounding_entry['track_id']
            timespan = grounding_entry['timespan']
            
            # Find matching action timespan
            for action in action_timespans:
                # Check if grounding timespan overlaps with action
                overlap = max(0, min(timespan[1], action['end']) - max(timespan[0], action['start']))
                if overlap > 0:
                    action['track_ids'].add(track_id)
        
        return action_timespans
    
    def get_action_track_ids(self, action_timespans: List[Dict]) -> Set[int]:
        """Get all track_ids that are performing actions."""
        action_track_ids = set()
        for action in action_timespans:
            action_track_ids.update(action['track_ids'])
        return action_track_ids
    
    def categorize_span_with_safety(
        self, 
        span_start: float, 
        span_end: float, 
        action_timespans: List[Dict],
        track_id: int,
        action_track_ids: Set[int]
    ) -> Tuple[str, bool]:
        """
        Categorize Normal span and check if full-frame safe.
        
        Returns:
            (span_type: str, is_full_frame_safe: bool)
        """
        # If track_id is performing action, not a Normal span
        if track_id in action_track_ids:
            return ('action_performer', False)
        
        # No actions in video
        if not action_timespans:
            return ('empty_grounding_video', True)
        
        # Check relationship with each action
        for action in action_timespans:
            action_start, action_end = action['start'], action['end']
            
            # Check temporal overlap
            overlap = max(0, min(span_end, action_end) - max(span_start, action_start))
            
            if overlap > 0:
                # Bystander during action → NOT safe for full-frame
                return ('bystander_during_action', False)
            
            # Check proximity (before action)
            if span_end < action_start:
                gap = action_start - span_end
                if gap <= self.bystander_before_window:
                    # Safe only if gap >= safety margin
                    is_safe = (gap >= self.full_frame_safety_margin)
                    return ('bystander_before_action', is_safe)
            
            # Check proximity (after action)
            if span_start > action_end:
                gap = span_start - action_end
                if gap <= self.bystander_after_window:
                    is_safe = (gap >= self.full_frame_safety_margin)
                    return ('bystander_after_action', is_safe)
        
        # No actions nearby
        return ('empty_grounding_video', True)
    
    def check_bbox_quality(self, pkl_data: Dict, track_id: int, 
                          start_sec: float, end_sec: float, fps: float) -> bool:
        """Check if bbox quality meets thresholds."""
        start_frame = int(start_sec * fps)
        end_frame = int(end_sec * fps)
        
        valid_frames = 0
        bbox_areas = []
        bbox_sizes = []
        
        for frame_idx in range(start_frame, end_frame + 1):
            if frame_idx in pkl_data and track_id in pkl_data[frame_idx]:
                bbox, conf, class_id = pkl_data[frame_idx][track_id]
                x1, y1, x2, y2 = bbox
                
                width = x2 - x1
                height = y2 - y1
                area = width * height
                
                # Check bbox area
                if area < self.min_bbox_area:
                    continue
                
                # Check aspect ratio
                aspect_ratio = width / max(height, 1)
                if aspect_ratio > self.max_bbox_aspect_ratio or aspect_ratio < (1 / self.max_bbox_aspect_ratio):
                    continue
                
                valid_frames += 1
                bbox_areas.append(area)
                bbox_sizes.append((width, height))
        
        # Check frame coverage
        total_frames = end_frame - start_frame + 1
        coverage = valid_frames / max(total_frames, 1)
        
        if valid_frames < self.min_valid_frames:
            return False
        
        if coverage < self.frame_coverage_ratio:
            return False
        
        # Check bbox stability (size variance)
        if len(bbox_areas) > 1:
            areas_array = np.array(bbox_areas)
            area_changes = np.abs(np.diff(areas_array)) / (areas_array[:-1] + 1e-6)
            
            # Count jumps
            jumps = np.sum(area_changes > self.bbox_jump_threshold)
            jump_ratio = jumps / len(area_changes)
            
            if jump_ratio > self.bbox_stability_threshold:
                return False
        
        return True
    
    def sample_spans_from_track(self, spans: List[Tuple[float, float]], 
                               strategy: str = 'distributed') -> List[Tuple[float, float]]:
        """Sample spans from track based on strategy."""
        if len(spans) <= self.max_spans_per_track:
            return spans
        
        if strategy == 'distributed':
            # Evenly distribute across timeline
            indices = np.linspace(0, len(spans) - 1, self.max_spans_per_track).astype(int)
            return [spans[i] for i in indices]
        elif strategy == 'start_middle_end':
            # Take from start, middle, and end
            if self.max_spans_per_track == 3:
                return [spans[0], spans[len(spans)//2], spans[-1]]
            else:
                indices = np.linspace(0, len(spans) - 1, self.max_spans_per_track).astype(int)
                return [spans[i] for i in indices]
        else:  # random
            indices = np.random.choice(len(spans), self.max_spans_per_track, replace=False)
            return [spans[i] for i in sorted(indices)]
    
    def build_normal_spans_for_video(
        self, 
        video_id: str, 
        annotations: Dict
    ) -> List[Dict]:
        """Build Normal spans for a single video."""
        normal_spans = []
        
        # Load grounding and PKL data
        grounding = self.load_grounding(video_id)
        pkl_data = self.load_pkl_data(video_id)
        
        if not pkl_data:
            logger.debug(f"No PKL data for {video_id}, skipping")
            return normal_spans
        
        # Get actual FPS from video file
        fps = self.get_video_fps(video_id)
        
        # Extract action timespans and track_ids
        action_timespans = self.get_action_timespans(video_id, annotations, grounding)
        action_track_ids = self.get_action_track_ids(action_timespans)
        
        # Extract track timespans from PKL using actual FPS
        track_timespans = self.extract_track_timespans(pkl_data, fps)
        
        # Process each track
        video_span_count = 0
        for track_id, spans in track_timespans.items():
            # Skip if track is performing action
            if self.exclude_action_track_ids and track_id in action_track_ids:
                continue
            
            # Sample spans based on strategy
            sampled_spans = self.sample_spans_from_track(spans, self.span_sampling_strategy)
            
            track_span_count = 0
            for start_sec, end_sec in sampled_spans:
                # Check quality
                if not self.check_bbox_quality(pkl_data, track_id, start_sec, end_sec, fps):
                    self.stats['spans_filtered_quality'] += 1
                    continue
                
                # Categorize span and check full-frame safety
                span_type, is_full_frame_safe = self.categorize_span_with_safety(
                    start_sec, end_sec, action_timespans, track_id, action_track_ids
                )
                
                # Skip action performers
                if span_type == 'action_performer':
                    continue
                
                # Create Normal span
                normal_span = {
                    'video': video_id,
                    'track_id': track_id,
                    'start': start_sec,
                    'end': end_sec,
                    'class': 'Normal',
                    'type': span_type,
                    'priority': self.normal_source_priorities.get(span_type, 1),
                    'full_frame_safe': is_full_frame_safe
                }
                
                normal_spans.append(normal_span)
                self.stats['spans_by_source'][span_type] += 1
                track_span_count += 1
                video_span_count += 1
                
                # Check quotas
                if track_span_count >= self.max_spans_per_track:
                    break
            
            if video_span_count >= self.max_normal_per_video:
                self.stats['spans_filtered_quota'] += 1
                break
        
        return normal_spans
    
    def build_all_normal_spans(self) -> List[Dict]:
        """Build Normal spans for ALL videos with grounding files."""
        logger.info(f"Building Normal spans from ALL videos with grounding files")
        
        # Load all videos and annotations
        all_videos = self.load_all_videos_with_grounding()
        annotations = self.load_annotations()
        
        all_normal_spans = []
        
        # Process each video
        for video_id in tqdm(all_videos, desc=f"Processing all videos"):
            self.stats['total_videos'] += 1
            
            normal_spans = self.build_normal_spans_for_video(video_id, annotations)
            
            if normal_spans:
                self.stats['videos_with_normal'] += 1
                all_normal_spans.extend(normal_spans)
        
        self.stats['total_spans_generated'] = len(all_normal_spans)
        
        logger.info(f"Generated {len(all_normal_spans)} Normal spans from {len(all_videos)} videos")
        logger.info(f"Spans by source: {dict(self.stats['spans_by_source'])}")
        
        return all_normal_spans
    
    def save_results(self, normal_spans: List[Dict], out_dir: str = './'):
        """Save Normal spans and statistics."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        # Save Normal spans (all videos, split assignment happens in merge step)
        spans_file = out_path / f"normal_spans_all.json"
        with open(spans_file, 'w') as f:
            json.dump(normal_spans, f, indent=2)
        logger.info(f"Saved Normal spans to {spans_file}")
        
        # Save statistics
        stats_file = out_path / f"normal_stats_all.json"
        with open(stats_file, 'w') as f:
            json.dump(self.stats, f, indent=2)
        logger.info(f"Saved statistics to {stats_file}")
        
        # Generate quality report
        report_file = out_path / f"normal_quality_all.txt"
        with open(report_file, 'w') as f:
            f.write(f"Normal Span Mining Quality Report - ALL Videos\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Total videos processed: {self.stats['total_videos']}\n")
            f.write(f"Videos with Normal spans: {self.stats['videos_with_normal']}\n")
            f.write(f"Total spans generated: {self.stats['total_spans_generated']}\n\n")
            f.write("Spans by source:\n")
            for source, count in self.stats['spans_by_source'].items():
                pct = 100 * count / max(self.stats['total_spans_generated'], 1)
                f.write(f"  {source}: {count} ({pct:.1f}%)\n")
            f.write(f"\nFiltered by quality: {self.stats['spans_filtered_quality']}\n")
            f.write(f"Filtered by duration: {self.stats['spans_filtered_duration']}\n")
            f.write(f"Filtered by quota: {self.stats['spans_filtered_quota']}\n")
        
        logger.info(f"Saved quality report to {report_file}")


def main():
    parser = argparse.ArgumentParser(description='Build Normal spans from ALL videos with grounding files')
    parser.add_argument('--out_dir', type=str, default='./', 
                       help='Output directory (default: ./)')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Phase 1.1: Multi-Track Normal Mining (ALL Videos)")
    logger.info("=" * 60)
    logger.info("Processing ALL videos with grounding files...")
    logger.info("Split assignment will happen in Phase 1.2 (merge step)")
    logger.info("=" * 60 + "\n")
    
    # Process all videos (no split filtering)
    builder = NormalSpanBuilder(split='all')  # split is not used anymore
    normal_spans = builder.build_all_normal_spans()
    builder.save_results(normal_spans, out_dir=args.out_dir)
    
    logger.info("\n" + "=" * 60)
    logger.info("Phase 1.1 Normal Mining Complete!")
    logger.info(f"Generated {len(normal_spans)} Normal spans")
    logger.info("Next step: Run merge_dataset.py to combine with actions and split into train/val")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()

