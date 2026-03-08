"""
Create stratified subsets for action classification - Phase 3

This script generates stratified subsets (tiny, small, medium, large, full) 
from the merged dataset variants while preserving class distribution and 
ensuring video diversity.

Usage:
    python create_subsets.py --splits train val [--strategy stratified] [--in_dir ./] [--out_dir ./]
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple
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


# Subset configurations (updated for realistic training)
SUBSET_CONFIGS = {
    'tiny': {'max_videos': 150, 'target_samples': 250},
    'small': {'max_videos': 500, 'target_samples': 1200},
    'medium': {'max_videos': 2000, 'target_samples': 5000},
    'large': {'max_videos': 8000, 'target_samples': 15000},
    'full': {'max_videos': None, 'target_samples': None}
}


class SubsetCreator:
    """Create stratified subsets from dataset variants."""
    
    def __init__(self, split: str = 'train', strategy: str = 'stratified', normal_ratio: float = None):
        self.split = split
        self.strategy = strategy
        self.normal_ratio = normal_ratio  # Target Normal ratio (e.g., 0.40 = 40% Normal)
        
        # Load config parameters
        self.preserve_class_distribution = getattr(Config, 'PRESERVE_CLASS_DISTRIBUTION', True)
        self.max_samples_per_video = getattr(Config, 'MAX_SAMPLES_PER_VIDEO', 20)
        self.stratify_by_duration = getattr(Config, 'STRATIFY_BY_DURATION', True)
        
        logger.info(f"Initialized SubsetCreator for split={split}")
        logger.info(f"Strategy: {strategy}")
        if normal_ratio:
            logger.info(f"Target Normal ratio: {normal_ratio:.1%} (will balance action vs Normal)")
            self.preserve_class_distribution = False  # Override to apply Normal ratio
        else:
            logger.info(f"Preserve class distribution: {self.preserve_class_distribution}")
    
    def load_dataset(self, in_dir: str, variant: str) -> List[List]:
        """Load dataset variant."""
        dataset_file = Path(in_dir) / f"filtered_samples_{self.split}_{variant}.json"
        
        if not dataset_file.exists():
            logger.warning(f"Dataset variant file not found: {dataset_file}")
            return []
        
        with open(dataset_file, 'r') as f:
            dataset = json.load(f)
        
        logger.info(f"Loaded {len(dataset)} samples from {dataset_file}")
        
        return dataset
    
    def compute_class_distribution(self, dataset: List[List]) -> Dict[str, int]:
        """Compute class distribution."""
        class_counts = defaultdict(int)
        for sample in dataset:
            class_counts[sample[4]] += 1
        return dict(class_counts)
    
    def group_by_video(self, dataset: List[List]) -> Dict[str, List[List]]:
        """Group samples by video."""
        video_groups = defaultdict(list)
        for sample in dataset:
            video_groups[sample[0]].append(sample)
        return dict(video_groups)
    
    def compute_duration_category(self, start: float, end: float) -> str:
        """Categorize sample by duration."""
        duration = end - start
        if duration < 2.0:
            return 'short'
        elif duration < 4.0:
            return 'medium'
        else:
            return 'long'
    
    def apply_normal_ratio_balancing(self, dataset: List[List]) -> List[List]:
        """
        Balance dataset to achieve target Normal ratio.
        
        Strategy:
        - Keep ALL action samples
        - Undersample Normal samples to achieve target ratio
        - Random sampling ensures diversity (input already has mixed sources)
        """
        if not self.normal_ratio:
            return dataset
        
        # Separate actions and Normal
        actions = [s for s in dataset if s[4] != 'Normal']
        normal = [s for s in dataset if s[4] == 'Normal']
        
        n_actions = len(actions)
        n_normal = len(normal)
        
        # Calculate target Normal count
        # If ratio = 0.4, then Normal / Total = 0.4
        # So: Normal = 0.4 * Total = 0.4 * (Actions + Normal)
        # Solving: Normal = 0.4 * Actions / (1 - 0.4)
        target_normal = int(n_actions * self.normal_ratio / (1 - self.normal_ratio))
        
        logger.info(f"Applying Normal ratio balancing:")
        logger.info(f"  Actions: {n_actions} (keeping all)")
        logger.info(f"  Normal available: {n_normal}")
        logger.info(f"  Normal target: {target_normal} ({self.normal_ratio:.1%})")
        
        if n_normal <= target_normal:
            # Use all Normal samples
            logger.info(f"  Using all {n_normal} Normal samples (below target)")
            selected_normal = normal
        else:
            # Random undersample (preserves natural diversity from input)
            logger.info(f"  Undersampling Normal from {n_normal} to {target_normal}")
            indices = np.random.choice(len(normal), target_normal, replace=False)
            selected_normal = [normal[i] for i in indices]
        
        # Merge and shuffle
        balanced = actions + selected_normal
        np.random.shuffle(balanced)
        
        actual_ratio = len(selected_normal) / len(balanced)
        logger.info(f"  Final: {len(balanced)} samples ({actual_ratio:.1%} Normal)")
        
        return balanced
    
    def stratified_video_selection(self, dataset: List[List], target_videos: int, 
                                   target_samples: int) -> List[List]:
        """Select videos with stratified sampling."""
        # Group samples by video and class
        video_groups = self.group_by_video(dataset)
        class_dist = self.compute_class_distribution(dataset)
        
        # Compute class ratios
        total_samples = sum(class_dist.values())
        class_ratios = {cls: count / total_samples for cls, count in class_dist.items()}
        
        logger.info(f"Original class distribution: {class_dist}")
        logger.info(f"Class ratios: {class_ratios}")
        
        # Group videos by their dominant class
        video_classes = {}
        for video, samples in video_groups.items():
            video_class_counts = defaultdict(int)
            for sample in samples:
                video_class_counts[sample[4]] += 1
            # Dominant class
            dominant_class = max(video_class_counts, key=video_class_counts.get)
            video_classes[video] = dominant_class
        
        # Group videos by class
        class_videos = defaultdict(list)
        for video, video_class in video_classes.items():
            class_videos[video_class].append(video)
        
        # Select videos per class proportionally
        selected_videos = []
        for cls, videos in class_videos.items():
            target_cls_videos = int(target_videos * class_ratios[cls])
            target_cls_videos = max(1, target_cls_videos)  # At least 1 video per class
            
            if len(videos) <= target_cls_videos:
                selected_videos.extend(videos)
            else:
                # Random sample
                selected = np.random.choice(videos, target_cls_videos, replace=False)
                selected_videos.extend(selected)
        
        logger.info(f"Selected {len(selected_videos)} videos (target: {target_videos})")
        
        # Collect samples from selected videos
        subset_samples = []
        for video in selected_videos:
            video_samples = video_groups[video]
            
            # Limit samples per video
            if len(video_samples) > self.max_samples_per_video:
                # Sample uniformly
                indices = np.linspace(0, len(video_samples) - 1, self.max_samples_per_video).astype(int)
                video_samples = [video_samples[i] for i in indices]
            
            subset_samples.extend(video_samples)
        
        # If we have too many samples, undersample
        if target_samples and len(subset_samples) > target_samples:
            # Stratified undersample by class
            class_samples = defaultdict(list)
            for sample in subset_samples:
                class_samples[sample[4]].append(sample)
            
            final_samples = []
            for cls, samples in class_samples.items():
                target_cls_samples = int(target_samples * class_ratios[cls])
                if len(samples) <= target_cls_samples:
                    final_samples.extend(samples)
                else:
                    selected = np.random.choice(len(samples), target_cls_samples, replace=False)
                    final_samples.extend([samples[i] for i in selected])
            
            subset_samples = final_samples
        
        logger.info(f"Final subset: {len(subset_samples)} samples")
        
        return subset_samples
    
    def create_subset(self, dataset: List[List], subset_name: str) -> List[List]:
        """Create a single subset."""
        config = SUBSET_CONFIGS[subset_name]
        max_videos = config['max_videos']
        target_samples = config['target_samples']
        
        if subset_name == 'full':
            # Use all samples
            logger.info(f"Creating 'full' subset: using all {len(dataset)} samples")
            return dataset
        
        # Stratified video selection
        subset = self.stratified_video_selection(dataset, max_videos, target_samples)
        
        # Shuffle
        np.random.shuffle(subset)
        
        return subset
    
    def create_all_subsets(self, dataset: List[List], variant: str, out_dir: str):
        """Create all subsets for a dataset variant."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        # Create subsets directory
        subsets_dir = out_path / 'subsets' / variant
        subsets_dir.mkdir(parents=True, exist_ok=True)
        
        # Apply Normal ratio balancing FIRST (to full dataset)
        # This ensures all subsets have the same target ratio
        if self.normal_ratio:
            logger.info(f"\n{'='*60}")
            logger.info(f"Applying Normal Ratio Balancing to Full Dataset")
            logger.info(f"{'='*60}")
            dataset = self.apply_normal_ratio_balancing(dataset)
        
        subset_stats = {}
        
        # For val split, only create 'full' subset
        if self.split == 'val':
            subset_list = ['full']
            logger.info("Val split: Creating only 'full' subset")
        else:
            subset_list = ['tiny', 'small', 'medium', 'large', 'full']
        
        for subset_name in subset_list:
            logger.info(f"\n{'='*60}")
            logger.info(f"Creating subset: {subset_name}")
            logger.info(f"{'='*60}")
            
            subset = self.create_subset(dataset, subset_name)
            
            # Save subset
            subset_file = subsets_dir / f"filtered_samples_{self.split}_{subset_name}.json"
            with open(subset_file, 'w') as f:
                json.dump(subset, f, indent=2)
            logger.info(f"✓ Saved {subset_name} subset to {subset_file}")
            
            # Compute statistics
            class_dist = self.compute_class_distribution(subset)
            video_groups = self.group_by_video(subset)
            
            subset_stats[subset_name] = {
                'total_samples': len(subset),
                'unique_videos': len(video_groups),
                'class_distribution': class_dist,
                'class_ratios': {
                    cls: count / len(subset) 
                    for cls, count in class_dist.items()
                },
                'samples_per_video': {
                    'mean': np.mean([len(samples) for samples in video_groups.values()]),
                    'std': np.std([len(samples) for samples in video_groups.values()]),
                    'max': max([len(samples) for samples in video_groups.values()])
                }
            }
        
        # Save statistics
        stats_file = subsets_dir / f"subset_stats_{self.split}.json"
        with open(stats_file, 'w') as f:
            json.dump(subset_stats, f, indent=2)
        logger.info(f"✓ Saved statistics to {stats_file}")
        
        # Print summary
        self.print_summary(subset_stats, variant)
        
        return subset_stats
    
    def print_summary(self, subset_stats: Dict, variant: str):
        """Print summary of subsets."""
        logger.info(f"\n{'='*60}")
        logger.info(f"Subset Summary - Split: {self.split}, Variant: {variant}")
        logger.info(f"{'='*60}\n")
        
        for subset_name, stats in subset_stats.items():
            logger.info(f"{subset_name.upper()} Subset:")
            logger.info(f"  Total samples: {stats['total_samples']}")
            logger.info(f"  Unique videos: {stats['unique_videos']}")
            logger.info(f"  Class distribution:")
            for cls, count in stats['class_distribution'].items():
                ratio = stats['class_ratios'][cls]
                logger.info(f"    {cls}: {count} ({100*ratio:.1f}%)")
            logger.info(f"  Samples per video: mean={stats['samples_per_video']['mean']:.1f}, "
                       f"std={stats['samples_per_video']['std']:.1f}, "
                       f"max={stats['samples_per_video']['max']:.0f}")
            logger.info("")


def main():
    parser = argparse.ArgumentParser(description='Create stratified subsets with Normal ratio balancing')
    parser.add_argument('--splits', nargs='+', default=['train', 'val'],
                       help='Splits to process (default: train val)')
    parser.add_argument('--strategy', type=str, default='stratified',
                       choices=['stratified', 'random'],
                       help='Sampling strategy (default: stratified)')
    parser.add_argument('--normal_ratio', type=float, default=0.40,
                       help='Target Normal ratio in subsets (default: 0.40 = 40%%)')
    parser.add_argument('--in_dir', type=str, default='./',
                       help='Input directory with dataset variants (default: ./)')
    parser.add_argument('--out_dir', type=str, default='./',
                       help='Output directory (default: ./)')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Phase 3: Stratified Subset Creation with Normal Ratio Balancing")
    logger.info("=" * 60)
    logger.info(f"Target Normal ratio: {args.normal_ratio:.1%}")
    logger.info("=" * 60)
    
    for split in args.splits:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing split: {split}")
        logger.info(f"{'='*60}\n")
        
        creator = SubsetCreator(split=split, strategy=args.strategy, normal_ratio=args.normal_ratio)
        
        # Process both variants
        for variant in ['bbox', 'fullframe']:
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing variant: {variant}")
            logger.info(f"{'='*60}\n")
            
            dataset = creator.load_dataset(args.in_dir, variant)
            
            if not dataset:
                logger.warning(f"Skipping variant {variant} (no data found)")
                continue
            
            creator.create_all_subsets(dataset, variant, args.out_dir)
    
    logger.info("\n" + "=" * 60)
    logger.info("Subset Creation Complete!")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("1. Review subset statistics in subsets/{variant}/subset_stats_{split}.json")
    logger.info("2. Test training on tiny subset:")
    logger.info("   python train_classification.py --subset tiny --epochs 3")
    logger.info("3. Verify class distribution is preserved across subsets")


if __name__ == '__main__':
    main()

