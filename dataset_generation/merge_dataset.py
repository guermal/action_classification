"""
Merge actions + Normal samples with two-variant generation - Phase 1

This script merges action samples with Normal spans and creates two dataset variants:
1. Bbox-safe variant: Includes ALL Normal samples (for bbox crop training)
2. Full-frame-safe variant: Excludes temporally overlapping Normal (for full-frame training)

The script handles class balancing and generates statistics for each variant.

Usage:
    python merge_dataset.py --splits train val [--normal_ratio 0.40] [--in_dir ./] [--out_dir ./]
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List
from collections import defaultdict
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from action_classification.config import ClassificationConfig as Config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatasetMerger:
    """Merge actions + Normal and create two dataset variants."""
    
    def __init__(self, split: str = 'train', orphan_train_ratio: float = 0.80, issues_dir: str = './'):
        self.split = split
        self.orphan_train_ratio = orphan_train_ratio
        self.issues_dir = issues_dir
        
        # Load exclusion list for this split
        self.excluded_videos = self.load_issues_exclusion_list()
        
        logger.info(f"Initialized DatasetMerger for split={split}")
        logger.info(f"Orphan video split ratio (train): {orphan_train_ratio:.2f}")
        logger.info(f"Excluded videos from issues file: {len(self.excluded_videos)}")
    
    def load_issues_exclusion_list(self) -> set:
        """
        Load video IDs to exclude from issues_{split}.txt file.
        
        Format: Each line contains "video=<video_id> ..." 
        Extract video IDs and return as set for fast lookup.
        """
        issues_file = Path(self.issues_dir) / f"issues_{self.split}.txt"
        
        if not issues_file.exists():
            logger.warning(f"Issues file not found: {issues_file}")
            logger.warning("No videos will be excluded")
            return set()
        
        excluded = set()
        try:
            with open(issues_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('Examples'):
                        continue
                    # Extract video ID from "video=<video_id>"
                    if 'video=' in line:
                        parts = line.split()
                        for part in parts:
                            if part.startswith('video='):
                                video_id = part.replace('video=', '').strip()
                                excluded.add(video_id)
                                break
            
            logger.info(f"Loaded {len(excluded)} video IDs to exclude from {issues_file}")
        except Exception as e:
            logger.error(f"Error loading issues file {issues_file}: {e}")
            return set()
        
        return excluded
    
    def load_action_samples(self, in_dir: str) -> List[List]:
        """
        Load ONLY action samples (not Normal) from filtered_samples_{split}.json.
        
        We exclude old Normal samples since we're replacing them with new bbox-mined Normal samples.
        """
        samples_file = Path(in_dir) / f"filtered_samples_{self.split}.json"
        
        if not samples_file.exists():
            logger.error(f"Action samples file not found: {samples_file}")
            logger.error("Please ensure filtered_samples_{split}.json exists before merging")
            raise FileNotFoundError(f"Action samples file not found: {samples_file}")
        
        with open(samples_file, 'r') as f:
            all_samples = json.load(f)
        
        # Filter: keep only non-Normal samples (action samples)
        # Sample format: [video, track_id, start, end, class]
        action_samples = [s for s in all_samples if s[4] != 'Normal']
        old_normal_count = len(all_samples) - len(action_samples)
        
        logger.info(f"Loaded {len(all_samples)} total samples from {samples_file}")
        logger.info(f"  Action samples: {len(action_samples)}")
        logger.info(f"  Old Normal samples (excluded): {old_normal_count}")
        
        return action_samples
    
    def load_split_videos(self, in_dir: str) -> tuple:
        """
        Load video assignments from both train and val action samples.
        Returns (train_videos, val_videos).
        """
        train_videos = set()
        val_videos = set()
        
        for split_name in ['train', 'val']:
            samples_file = Path(in_dir) / f"filtered_samples_{split_name}.json"
            if samples_file.exists():
                with open(samples_file, 'r') as f:
                    samples = json.load(f)
                videos = set(s[0] for s in samples)
                if split_name == 'train':
                    train_videos = videos
                else:
                    val_videos = videos
                logger.info(f"Loaded {len(videos)} unique videos from {split_name} split")
        
        return train_videos, val_videos
    
    def split_orphan_videos(self, orphan_videos: set, seed: int = 42) -> tuple:
        """
        Split orphan videos (not in either train/val) using 80/20 ratio.
        Returns (orphan_train, orphan_val).
        """
        orphan_list = sorted(list(orphan_videos))  # Sort for reproducibility
        np.random.seed(seed)
        np.random.shuffle(orphan_list)
        
        split_idx = int(len(orphan_list) * self.orphan_train_ratio)
        orphan_train = set(orphan_list[:split_idx])
        orphan_val = set(orphan_list[split_idx:])
        
        logger.info(f"Split {len(orphan_videos)} orphan videos:")
        logger.info(f"  Train: {len(orphan_train)} ({100*self.orphan_train_ratio:.0f}%)")
        logger.info(f"  Val: {len(orphan_val)} ({100*(1-self.orphan_train_ratio):.0f}%)")
        
        return orphan_train, orphan_val
    
    def load_normal_spans(self, in_dir: str) -> List[Dict]:
        """
        Load Normal spans from normal_spans_all.json and assign to current split.
        
        Assignment logic:
        1. Videos in filtered_samples_train.json → train
        2. Videos in filtered_samples_val.json → val
        3. Orphan videos (not in either) → split 80/20 train/val
        4. Exclude videos from issues_{split}.txt
        """
        # Load ALL Normal spans
        spans_file = Path(in_dir) / f"normal_spans_all.json"
        
        if not spans_file.exists():
            logger.error(f"Normal spans file not found: {spans_file}")
            logger.error("Please run build_normal_spans.py first")
            raise FileNotFoundError(f"Normal spans file not found: {spans_file}")
        
        with open(spans_file, 'r') as f:
            all_normal_spans = json.load(f)
        
        logger.info(f"Loaded {len(all_normal_spans)} total Normal spans from {spans_file}")
        
        # Load video assignments from action splits
        train_action_videos, val_action_videos = self.load_split_videos(in_dir)
        
        # Identify orphan videos (in Normal spans but not in either action split)
        all_normal_videos = set(span['video'] for span in all_normal_spans)
        orphan_videos = all_normal_videos - train_action_videos - val_action_videos
        
        logger.info(f"Video distribution:")
        logger.info(f"  In train action split: {len(train_action_videos)}")
        logger.info(f"  In val action split: {len(val_action_videos)}")
        logger.info(f"  Orphan (empty grounding): {len(orphan_videos)}")
        
        # Split orphan videos 80/20
        orphan_train, orphan_val = self.split_orphan_videos(orphan_videos)
        
        # Combine video assignments for current split
        if self.split == 'train':
            assigned_videos = train_action_videos | orphan_train
        else:  # val
            assigned_videos = val_action_videos | orphan_val
        
        # Filter Normal spans by assigned videos
        normal_spans = [span for span in all_normal_spans if span['video'] in assigned_videos]
        logger.info(f"Assigned {len(normal_spans)} Normal spans to {self.split} split")
        
        # Exclude videos from issues file
        if self.excluded_videos:
            before_exclusion = len(normal_spans)
            normal_spans = [span for span in normal_spans if span['video'] not in self.excluded_videos]
            excluded_count = before_exclusion - len(normal_spans)
            logger.info(f"Excluded {excluded_count} Normal spans from {len(self.excluded_videos)} problematic videos")
            logger.info(f"Remaining Normal spans: {len(normal_spans)}")
        
        # Log breakdown by source type
        source_counts = defaultdict(int)
        for span in normal_spans:
            source_counts[span['type']] += 1
        logger.info(f"Normal spans breakdown by source:")
        for source, count in sorted(source_counts.items()):
            logger.info(f"  {source}: {count}")
        
        return normal_spans
    
    def convert_normal_span_to_sample(self, span: Dict) -> List:
        """Convert Normal span dict to sample format [video, track_id, start, end, class]."""
        return [
            span['video'],
            span['track_id'],
            span['start'],
            span['end'],
            'Normal'
        ]
    
    def merge_all_samples(self, action_samples: List[List], normal_samples: List[List]) -> List[List]:
        """
        Merge ALL action and Normal samples without ratio balancing.
        Ratio balancing will be applied later in subset creation.
        """
        n_actions = len(action_samples)
        n_normal = len(normal_samples)
        
        logger.info(f"Merging ALL samples (no ratio balancing):")
        logger.info(f"  Actions: {n_actions}")
        logger.info(f"  Normal: {n_normal}")
        
        # Merge and shuffle
        merged = action_samples + normal_samples
        np.random.shuffle(merged)
        
        # Calculate actual ratio
        actual_ratio = n_normal / len(merged) if len(merged) > 0 else 0
        
        logger.info(f"Merged dataset: {len(merged)} total samples")
        logger.info(f"  Actions: {n_actions} ({100*(1-actual_ratio):.1f}%)")
        logger.info(f"  Normal: {n_normal} ({100*actual_ratio:.1f}%)")
        
        return merged
    
    def compute_statistics(self, dataset: List[List], normal_spans: List[Dict], 
                          variant_name: str) -> Dict:
        """Compute statistics for a dataset variant."""
        # Count classes
        class_counts = defaultdict(int)
        for sample in dataset:
            class_counts[sample[4]] += 1
        
        # Count Normal by source type
        normal_samples = [s for s in dataset if s[4] == 'Normal']
        normal_videos = set(s[0] for s in normal_samples)
        
        # Map samples back to spans to get types
        sample_to_span = {}
        for span in normal_spans:
            key = (span['video'], span['track_id'], span['start'], span['end'])
            sample_to_span[key] = span
        
        normal_breakdown = defaultdict(int)
        for sample in normal_samples:
            key = (sample[0], sample[1], sample[2], sample[3])
            if key in sample_to_span:
                span_type = sample_to_span[key]['type']
                normal_breakdown[span_type] += 1
        
        stats = {
            'variant': variant_name,
            'total_samples': len(dataset),
            'class_counts': dict(class_counts),
            'class_ratios': {
                cls: count / len(dataset) 
                for cls, count in class_counts.items()
            },
            'normal_breakdown': dict(normal_breakdown),
            'unique_videos': len(set(s[0] for s in dataset)),
            'normal_unique_videos': len(normal_videos)
        }
        
        return stats
    
    def merge_and_create_variants(self, in_dir: str, out_dir: str):
        """Main method to merge and create two variants."""
        logger.info(f"\n{'='*60}")
        logger.info(f"Merging dataset for split: {self.split}")
        logger.info(f"{'='*60}\n")
        
        # Load data
        action_samples = self.load_action_samples(in_dir)
        normal_spans = self.load_normal_spans(in_dir)
        
        # Convert Normal spans to samples
        all_normal_samples = [self.convert_normal_span_to_sample(span) for span in normal_spans]
        
        # === Variant 1: Bbox-Safe (all Normal samples) ===
        logger.info("\n" + "="*60)
        logger.info("Creating Variant 1: Bbox-Safe (includes ALL Normal samples)")
        logger.info("="*60)
        
        bbox_normal = all_normal_samples
        bbox_dataset = self.merge_all_samples(action_samples, bbox_normal)
        
        # Save bbox variant
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        bbox_file = out_path / f"filtered_samples_{self.split}_bbox.json"
        with open(bbox_file, 'w') as f:
            json.dump(bbox_dataset, f, indent=2)
        logger.info(f"✓ Saved bbox variant to {bbox_file}")
        
        # === Variant 2: Full-Frame-Safe (filtered Normal) ===
        logger.info("\n" + "="*60)
        logger.info("Creating Variant 2: Full-Frame-Safe (excludes temporally overlapping Normal)")
        logger.info("="*60)
        
        # Filter for full-frame-safe spans
        fullframe_spans = [span for span in normal_spans if span.get('full_frame_safe', False)]
        fullframe_normal = [self.convert_normal_span_to_sample(span) for span in fullframe_spans]
        
        logger.info(f"Filtered Normal: {len(fullframe_normal)}/{len(all_normal_samples)} "
                   f"are full-frame-safe")
        
        fullframe_dataset = self.merge_all_samples(action_samples, fullframe_normal)
        
        # Save fullframe variant
        fullframe_file = out_path / f"filtered_samples_{self.split}_fullframe.json"
        with open(fullframe_file, 'w') as f:
            json.dump(fullframe_dataset, f, indent=2)
        logger.info(f"✓ Saved full-frame variant to {fullframe_file}")
        
        # === Generate Statistics ===
        logger.info("\n" + "="*60)
        logger.info("Computing Statistics")
        logger.info("="*60)
        
        bbox_stats = self.compute_statistics(bbox_dataset, normal_spans, 'bbox-safe')
        fullframe_stats = self.compute_statistics(fullframe_dataset, normal_spans, 'full-frame-safe')
        
        stats = {
            'split': self.split,
            'orphan_train_ratio': self.orphan_train_ratio,
            'bbox_variant': bbox_stats,
            'fullframe_variant': fullframe_stats,
            'excluded_overlapping': len(all_normal_samples) - len(fullframe_normal)
        }
        
        # Save statistics
        stats_file = out_path / f"dataset_variants_stats_{self.split}.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"✓ Saved statistics to {stats_file}")
        
        # === Print Summary ===
        self.print_summary(stats)
        
        return stats
    
    def print_summary(self, stats: Dict):
        """Print summary of dataset variants."""
        logger.info("\n" + "="*60)
        logger.info(f"Dataset Variants Summary - Split: {self.split}")
        logger.info("="*60 + "\n")
        
        bbox_stats = stats['bbox_variant']
        fullframe_stats = stats['fullframe_variant']
        
        logger.info("Bbox-safe variant:")
        logger.info(f"  Total samples: {bbox_stats['total_samples']}")
        logger.info(f"  Class distribution:")
        for cls, count in bbox_stats['class_counts'].items():
            ratio = bbox_stats['class_ratios'][cls]
            logger.info(f"    {cls}: {count} ({100*ratio:.1f}%)")
        logger.info(f"  Normal breakdown:")
        for source, count in bbox_stats['normal_breakdown'].items():
            logger.info(f"    {source}: {count}")
        logger.info(f"  Unique videos: {bbox_stats['unique_videos']}")
        
        logger.info("\nFull-frame-safe variant:")
        logger.info(f"  Total samples: {fullframe_stats['total_samples']}")
        logger.info(f"  Class distribution:")
        for cls, count in fullframe_stats['class_counts'].items():
            ratio = fullframe_stats['class_ratios'][cls]
            logger.info(f"    {cls}: {count} ({100*ratio:.1f}%)")
        logger.info(f"  Normal breakdown:")
        for source, count in fullframe_stats['normal_breakdown'].items():
            logger.info(f"    {source}: {count}")
        logger.info(f"  Unique videos: {fullframe_stats['unique_videos']}")
        logger.info(f"  Excluded overlapping: {stats['excluded_overlapping']}")


def main():
    parser = argparse.ArgumentParser(description='Merge actions + Normal with two variants')
    parser.add_argument('--splits', nargs='+', default=['train', 'val'],
                       help='Splits to process (default: train val)')
    parser.add_argument('--orphan_train_ratio', type=float, default=0.80,
                       help='Fraction of orphan videos assigned to train (default: 0.80)')
    parser.add_argument('--in_dir', type=str, default='./',
                       help='Input directory with normal_spans and filtered_samples (default: ./)')
    parser.add_argument('--out_dir', type=str, default='./',
                       help='Output directory (default: ./)')
    parser.add_argument('--issues_dir', type=str, default='./',
                       help='Directory containing issues_{split}.txt files (default: ./)')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Phase 1.2: Dataset Merger with Two Variants")
    logger.info("=" * 60)
    logger.info(f"Orphan video split: {args.orphan_train_ratio:.0%} train / {1-args.orphan_train_ratio:.0%} val")
    logger.info("Note: Ratio balancing will be applied in subset creation (create_subsets.py)")
    logger.info("=" * 60)
    
    for split in args.splits:
        merger = DatasetMerger(split=split, orphan_train_ratio=args.orphan_train_ratio, issues_dir=args.issues_dir)
        stats = merger.merge_and_create_variants(in_dir=args.in_dir, out_dir=args.out_dir)
    
    logger.info("\n" + "=" * 60)
    logger.info("Dataset Merging Complete!")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("1. Review statistics in dataset_variants_stats_{split}.json")
    logger.info("2. Verify both variants have expected sample counts")
    logger.info("3. Run create_subsets.py to generate tiny/medium/full with 40-50% Normal ratio:")
    logger.info("   python create_subsets.py --normal_ratio 0.40")
    logger.info("4. Test training with both variants:")
    logger.info("   - Bbox mode: python train_classification.py --subset tiny")
    logger.info("   - Full-frame: python train_classification.py --subset tiny --use_full_image")


if __name__ == '__main__':
    main()

