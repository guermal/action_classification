#!/usr/bin/env python3
"""
Simple Test Script for FixedActionClassificationLoader

This script provides a quick and simple way to test the loader
with the tiny subset to verify basic functionality.
"""

import os
import sys
import logging
import time
import traceback
from collections import Counter

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fixed_classification_loader import FixedActionClassificationLoader, action_ids

# Set up simple logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_loader_basic():
    """Basic test of the loader functionality"""
    print("=" * 60)
    print("TESTING ACTION CLASSIFICATION LOADER")
    print("=" * 60)
    
    try:
        # Initialize loader with tiny subset
        print("1. Initializing loader...")
        loader = FixedActionClassificationLoader(
            split='train',
            subset='tiny',
            work_memory_length=16,
            work_memory_sample_rate=1,
            cache_dir="/tmp/video_cache_test",
            max_cache_size=3
        )
        
        # Get dataset info
        info = loader.get_dataset_info()
        print(f"   ✓ Loader initialized successfully!")
        print(f"   - Split: {info['split']}")
        print(f"   - Subset: {info['subset']}")
        print(f"   - Total samples: {info['total_samples']}")
        print(f"   - Unique videos: {info['unique_videos']}")
        print(f"   - Work memory length: {info['work_memory_length']}")
        
        if info['total_samples'] == 0:
            print("   ⚠️  No samples found in dataset!")
            return
        
        print(f"\n2. Testing first 10 samples...")
        
        # Test first 10 samples
        successful_samples = 0
        failed_samples = 0
        class_counts = Counter()
        processing_times = []
        frame_shapes = []
        
        for i in range(min(10, len(loader))):
            try:
                print(f"   Testing sample {i+1}/10...", end=" ")
                
                start_time = time.time()
                frames, target = loader[i]
                processing_time = time.time() - start_time
                
                # Get sample info
                if i < len(loader.dataset):
                    video_name, track_id, action_start, action_end, action_class = loader.dataset[i]
                    class_counts[action_class] += 1
                    
                    print(f"✓ SUCCESS")
                    print(f"     - Video: {video_name}")
                    print(f"     - Track ID: {track_id}")
                    print(f"     - Action: {action_class} (class {target})")
                    print(f"     - Frames shape: {frames.shape}")
                    print(f"     - Processing time: {processing_time:.2f}s")
                    print(f"     - Time span: {action_start:.2f}s - {action_end:.2f}s")
                else:
                    print(f"✓ SUCCESS (no metadata)")
                    print(f"     - Frames shape: {frames.shape}")
                    print(f"     - Target: {target}")
                    print(f"     - Processing time: {processing_time:.2f}s")
                
                successful_samples += 1
                processing_times.append(processing_time)
                frame_shapes.append(frames.shape)
                
            except Exception as e:
                print(f"✗ FAILED")
                print(f"     - Error: {str(e)}")
                failed_samples += 1
                
                # Print more detailed error for debugging
                if i < 3:  # Only show traceback for first 3 failures
                    print(f"     - Traceback: {traceback.format_exc()}")
        
        print(f"\n3. Test Results Summary:")
        print(f"   - Successful samples: {successful_samples}")
        print(f"   - Failed samples: {failed_samples}")
        print(f"   - Success rate: {successful_samples/(successful_samples+failed_samples)*100:.1f}%")
        
        if processing_times:
            print(f"   - Average processing time: {sum(processing_times)/len(processing_times):.2f}s")
            print(f"   - Min processing time: {min(processing_times):.2f}s")
            print(f"   - Max processing time: {max(processing_times):.2f}s")
        
        if frame_shapes:
            unique_shapes = set(str(shape) for shape in frame_shapes)
            print(f"   - Unique frame shapes: {unique_shapes}")
            
            # Check if shapes are correct
            expected_shape = (16, 3, 224, 224)
            correct_shapes = sum(1 for shape in frame_shapes if shape == expected_shape)
            print(f"   - Correct shapes ({expected_shape}): {correct_shapes}/{len(frame_shapes)}")
        
        if class_counts:
            print(f"   - Class distribution:")
            for action_class, count in class_counts.most_common():
                print(f"     - {action_class}: {count}")
        
        print(f"\n4. Testing error handling...")
        
        # Test invalid indices
        try:
            loader[len(loader)]
            print("   ⚠️  Expected error for invalid index, but got result")
        except Exception as e:
            print(f"   ✓ Correctly handled invalid index: {type(e).__name__}")
        
        try:
            loader[-1]
            print("   ⚠️  Expected error for negative index, but got result")
        except Exception as e:
            print(f"   ✓ Correctly handled negative index: {type(e).__name__}")
        
        print(f"\n5. Testing all samples in dataset...")
        print(f"   This will test all {len(loader)} samples. Continue? (y/n): ", end="")
        
        # For automated testing, we'll test a few more samples
        if len(loader) > 10:
            print("y (automated)")
            print(f"   Testing samples 11-{min(20, len(loader))}...")
            
            additional_successful = 0
            additional_failed = 0
            
            for i in range(10, min(20, len(loader))):
                try:
                    frames, target = loader[i]
                    additional_successful += 1
                except Exception as e:
                    additional_failed += 1
                    if additional_failed <= 3:  # Show first few errors
                        print(f"     Sample {i+1} failed: {e}")
            
            print(f"   Additional samples - Success: {additional_successful}, Failed: {additional_failed}")
        
        print(f"\n6. Cleanup...")
        loader.cleanup()
        print(f"   ✓ Cleanup completed")
        
        print(f"\n" + "=" * 60)
        print("TEST COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        print(f"Traceback: {traceback.format_exc()}")
        return False
    
    return True

def test_loader_detailed():
    """More detailed test with specific checks"""
    print("\n" + "=" * 60)
    print("DETAILED LOADER TEST")
    print("=" * 60)
    
    try:
        loader = FixedActionClassificationLoader(
            split='train',
            subset='tiny',
            work_memory_length=16,
            work_memory_sample_rate=1
        )
        
        print(f"Dataset size: {len(loader)}")
        
        if len(loader) == 0:
            print("No samples in dataset!")
            return
        
        # Test a few samples with detailed output
        for i in range(min(3, len(loader))):
            print(f"\n--- Testing Sample {i} ---")
            
            try:
                frames, target = loader[i]
                
                print(f"Frames shape: {frames.shape}")
                print(f"Target: {target}")
                print(f"Frames dtype: {frames.dtype}")
                print(f"Frames min/max: {frames.min():.3f}/{frames.max():.3f}")
                
                # Check if frames are valid
                if torch.isnan(frames).any():
                    print("⚠️  WARNING: NaN values found in frames!")
                if torch.isinf(frames).any():
                    print("⚠️  WARNING: Inf values found in frames!")
                
                # Get metadata
                if i < len(loader.dataset):
                    video_name, track_id, action_start, action_end, action_class = loader.dataset[i]
                    print(f"Video: {video_name}")
                    print(f"Track ID: {track_id}")
                    print(f"Action class: {action_class}")
                    print(f"Time span: {action_start:.2f}s - {action_end:.2f}s")
                
            except Exception as e:
                print(f"Error: {e}")
                print(f"Traceback: {traceback.format_exc()}")
        
        loader.cleanup()
        
    except Exception as e:
        print(f"Detailed test failed: {e}")

if __name__ == "__main__":
    # Run basic test
    success = test_loader_basic()
    
    if success:
        # Run detailed test
        test_loader_detailed()
