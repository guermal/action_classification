"""
Extract Video Lists from Subsets

This script extracts unique video IDs from each subset and saves them to text files.
These lists can be shared with your team to know which videos are used in each subset.

Usage:
    python extract_video_lists.py
    
Output:
    Creates video_lists/ directory with text files for each subset:
    - video_lists/bbox/train_tiny_videos.txt
    - video_lists/bbox/train_small_videos.txt
    - etc.
"""

import json
import os
from pathlib import Path
from collections import defaultdict

def extract_video_lists():
    """Extract unique video IDs from all subsets."""
    
    base_dir = Path(__file__).parent
    subsets_dir = base_dir / 'subsets'
    output_dir = base_dir / 'video_lists'
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    
    print("="*60)
    print("Extracting Video Lists from Subsets")
    print("="*60)
    
    stats = defaultdict(lambda: {'videos': 0, 'samples': 0})
    
    # Process both variants
    for variant in ['bbox', 'fullframe']:
        variant_dir = subsets_dir / variant
        if not variant_dir.exists():
            print(f"⚠️  Variant directory not found: {variant_dir}")
            continue
        
        variant_output = output_dir / variant
        variant_output.mkdir(exist_ok=True)
        
        print(f"\n📂 Processing variant: {variant}")
        print("-"*60)
        
        # Find all subset files
        subset_files = sorted(variant_dir.glob('filtered_samples_*.json'))
        
        for subset_file in subset_files:
            # Parse filename: filtered_samples_{split}_{subset}.json
            filename = subset_file.stem
            parts = filename.replace('filtered_samples_', '').split('_')
            if len(parts) != 2:
                continue
            
            split, subset = parts
            
            # Load samples
            with open(subset_file, 'r') as f:
                samples = json.load(f)
            
            # Extract unique videos (samples format: [video, track_id, start, end, class])
            videos = sorted(set(sample[0] for sample in samples))
            
            # Save to text file
            output_file = variant_output / f"{split}_{subset}_videos.txt"
            with open(output_file, 'w') as f:
                f.write(f"# Video List for {variant.upper()} - {split.upper()} - {subset.upper()}\n")
                f.write(f"# Total Videos: {len(videos)}\n")
                f.write(f"# Total Samples: {len(samples)}\n")
                f.write(f"# Generated from: {subset_file.name}\n")
                f.write("#\n")
                for video in videos:
                    f.write(f"{video}\n")
            
            # Print stats
            print(f"  ✓ {split}_{subset:8s}: {len(videos):6d} videos, {len(samples):6d} samples -> {output_file.relative_to(base_dir)}")
            
            # Track overall stats
            key = f"{variant}_{split}_{subset}"
            stats[key]['videos'] = len(videos)
            stats[key]['samples'] = len(samples)
    
    # Summary
    print("\n" + "="*60)
    print("Video List Extraction Complete!")
    print("="*60)
    print(f"\n📁 Output directory: {output_dir.relative_to(base_dir)}/")
    print(f"\n📊 Summary:")
    
    for variant in ['bbox', 'fullframe']:
        print(f"\n  {variant.upper()} Variant:")
        for split in ['train', 'val']:
            split_stats = [k for k in stats.keys() if k.startswith(f"{variant}_{split}")]
            if split_stats:
                print(f"    {split.capitalize()}:")
                for key in sorted(split_stats):
                    subset = key.split('_')[-1]
                    print(f"      {subset:8s}: {stats[key]['videos']:6d} videos, {stats[key]['samples']:6d} samples")
    
    print("\n💡 Usage:")
    print("   - Share these video lists with your team")
    print("   - Use them to download specific subset videos")
    print("   - Reference them for data validation")
    print("   - Video IDs can be used with S3/storage systems")
    
    print("\n📝 Example:")
    print(f"   cat {output_dir.relative_to(base_dir)}/bbox/train_tiny_videos.txt")
    print()

if __name__ == '__main__':
    try:
        extract_video_lists()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()




