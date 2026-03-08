#!/usr/bin/env python3
"""
Data Validation Script for Action Classification Loader

This script validates that the loader correctly loads and processes data
by checking data integrity, shapes, and consistency.
"""

import os
import sys
import json
import logging
from collections import defaultdict, Counter
import numpy as np
import torch

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fixed_classification_loader import FixedActionClassificationLoader, action_ids

def validate_dataset_integrity():
    """Validate the integrity of the loaded dataset"""
    print("=" * 60)
    print("DATASET INTEGRITY VALIDATION")
    print("=" * 60)
    
    try:
        # Initialize loader
        loader = FixedActionClassificationLoader(
            split='train',
            subset='tiny',
            work_memory_length=16,
            work_memory_sample_rate=1,
            delete_cached_after_use=True
        )
        
        print(f"Dataset loaded: {len(loader)} samples")
        
        if len(loader) == 0:
            print("❌ No samples found in dataset!")
            return False
        
        # Validation counters
        valid_samples = 0
        invalid_samples = 0
        shape_errors = 0
        target_errors = 0
        processing_errors = 0
        
        # Data tracking
        frame_shapes = []
        targets = []
        action_classes = []
        video_names = []
        processing_times = []
        
        print(f"\nValidating {min(20, len(loader))} samples...")
        
        for i in range(min(20, len(loader))):
            try:
                print(f"Sample {i+1:2d}: ", end="")
                
                # Load sample
                frames, target = loader[i]
                
                # Check frame shape
                expected_shape = (16, 3, 224, 224)
                if frames.shape != expected_shape:
                    print(f"❌ Wrong shape {frames.shape} (expected {expected_shape})")
                    shape_errors += 1
                    continue
                
                # Check target validity
                if not isinstance(target, int) or target < 0 or target >= len(action_ids):
                    print(f"❌ Invalid target {target}")
                    target_errors += 1
                    continue
                
                # Check for NaN or Inf values
                if torch.isnan(frames).any() or torch.isinf(frames).any():
                    print(f"❌ Contains NaN/Inf values")
                    continue
                
                # Check frame value range (should be normalized)
                if frames.min() < -3 or frames.max() > 3:
                    print(f"⚠️  Unusual value range: [{frames.min():.3f}, {frames.max():.3f}]")
                
                # Get metadata
                if i < len(loader.dataset):
                    video_name, track_id, action_start, action_end, action_class = loader.dataset[i]
                    video_names.append(video_name)
                    action_classes.append(action_class)
                
                # Record valid data
                frame_shapes.append(frames.shape)
                targets.append(target)
                valid_samples += 1
                
                print(f"✅ Valid - Class: {action_class if i < len(loader.dataset) else 'Unknown'}, Target: {target}")
                
            except Exception as e:
                print(f"❌ Error: {str(e)}")
                processing_errors += 1
                invalid_samples += 1
        
        # Summary
        print(f"\n" + "=" * 40)
        print("VALIDATION SUMMARY")
        print("=" * 40)
        print(f"Total samples tested: {min(20, len(loader))}")
        print(f"Valid samples: {valid_samples}")
        print(f"Invalid samples: {invalid_samples}")
        print(f"Success rate: {valid_samples/(valid_samples+invalid_samples)*100:.1f}%")
        
        if shape_errors > 0:
            print(f"❌ Shape errors: {shape_errors}")
        if target_errors > 0:
            print(f"❌ Target errors: {target_errors}")
        if processing_errors > 0:
            print(f"❌ Processing errors: {processing_errors}")
        
        # Data analysis
        if valid_samples > 0:
            print(f"\nData Analysis:")
            print(f"- Unique frame shapes: {len(set(str(s) for s in frame_shapes))}")
            print(f"- Target range: {min(targets)} to {max(targets)}")
            print(f"- Unique targets: {len(set(targets))}")
            
            if action_classes:
                class_counts = Counter(action_classes)
                print(f"- Action class distribution:")
                for action_class, count in class_counts.most_common():
                    print(f"  - {action_class}: {count}")
            
            if video_names:
                unique_videos = len(set(video_names))
                print(f"- Unique videos: {unique_videos}")
        
        # Cleanup
        loader.cleanup()
        
        return valid_samples > 0 and invalid_samples == 0
        
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        return False

def check_data_consistency():
    """Check data consistency across samples"""
    print(f"\n" + "=" * 60)
    print("DATA CONSISTENCY CHECK")
    print("=" * 60)
    
    try:
        loader = FixedActionClassificationLoader(
            split='train',
            subset='tiny',
            work_memory_length=16,
            work_memory_sample_rate=1,
            delete_cached_after_use=True
        )
        
        if len(loader) == 0:
            print("No samples to check")
            return
        
        # Check first few samples for consistency
        print("Checking data consistency...")
        
        sample_data = []
        for i in range(min(5, len(loader))):
            try:
                frames, target = loader[i]
                sample_data.append({
                    'index': i,
                    'frames_shape': frames.shape,
                    'target': target,
                    'frames_dtype': frames.dtype,
                    'frames_range': (frames.min().item(), frames.max().item())
                })
            except Exception as e:
                print(f"Error loading sample {i}: {e}")
        
        if sample_data:
            print(f"\nSample data consistency:")
            
            # Check shape consistency
            shapes = [s['frames_shape'] for s in sample_data]
            if len(set(str(s) for s in shapes)) == 1:
                print(f"✅ All samples have consistent shape: {shapes[0]}")
            else:
                print(f"❌ Inconsistent shapes: {set(str(s) for s in shapes)}")
            
            # Check dtype consistency
            dtypes = [s['frames_dtype'] for s in sample_data]
            if len(set(dtypes)) == 1:
                print(f"✅ All samples have consistent dtype: {dtypes[0]}")
            else:
                print(f"❌ Inconsistent dtypes: {set(dtypes)}")
            
            # Check value ranges
            ranges = [s['frames_range'] for s in sample_data]
            min_vals = [r[0] for r in ranges]
            max_vals = [r[1] for r in ranges]
            print(f"Value ranges: min=[{min(min_vals):.3f}, {max(min_vals):.3f}], max=[{min(max_vals):.3f}, {max(max_vals):.3f}]")
            
            # Check targets
            targets = [s['target'] for s in sample_data]
            print(f"Targets: {targets}")
            print(f"Target range: {min(targets)} to {max(targets)}")
        
        loader.cleanup()
        
    except Exception as e:
        print(f"Consistency check failed: {e}")

def test_edge_cases():
    """Test edge cases and error handling"""
    print(f"\n" + "=" * 60)
    print("EDGE CASE TESTING")
    print("=" * 60)
    
    try:
        loader = FixedActionClassificationLoader(
            split='train',
            subset='tiny',
            work_memory_length=16,
            work_memory_sample_rate=1,
            delete_cached_after_use=True
        )
        
        print("Testing edge cases...")
        
        # Test with empty dataset
        if len(loader) == 0:
            print("❌ Dataset is empty - cannot test edge cases")
            return
        
        # Test boundary indices
        print(f"Dataset size: {len(loader)}")
        
        # Test first sample
        try:
            frames, target = loader[0]
            print(f"✅ First sample (index 0): shape={frames.shape}, target={target}")
        except Exception as e:
            print(f"❌ First sample failed: {e}")
        
        # Test last sample
        try:
            frames, target = loader[len(loader)-1]
            print(f"✅ Last sample (index {len(loader)-1}): shape={frames.shape}, target={target}")
        except Exception as e:
            print(f"❌ Last sample failed: {e}")
        
        # Test invalid indices
        try:
            loader[len(loader)]
            print("❌ Should have failed for index beyond range")
        except Exception as e:
            print(f"✅ Correctly handled out-of-range index: {type(e).__name__}")
        
        try:
            loader[-1]
            print("❌ Should have failed for negative index")
        except Exception as e:
            print(f"✅ Correctly handled negative index: {type(e).__name__}")
        
        loader.cleanup()
        
    except Exception as e:
        print(f"Edge case testing failed: {e}")

def main():
    """Main validation function"""
    print("ACTION CLASSIFICATION LOADER VALIDATION")
    print("=" * 60)
    
    # Run all validation tests
    integrity_ok = validate_dataset_integrity()
    check_data_consistency()
    test_edge_cases()
    
    print(f"\n" + "=" * 60)
    if integrity_ok:
        print("✅ VALIDATION COMPLETED SUCCESSFULLY")
    else:
        print("❌ VALIDATION FAILED - CHECK ERRORS ABOVE")
    print("=" * 60)

if __name__ == "__main__":
    main()
