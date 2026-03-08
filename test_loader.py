#!/usr/bin/env python3
"""
Comprehensive Test Script for FixedActionClassificationLoader

This script tests the action classification loader with the tiny subset
to verify that data loading, frame processing, and error handling work correctly.
"""

import os
import sys
import json
import logging
import time
import traceback
from typing import List, Tuple, Dict, Any
import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import argparse

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from fixed_classification_loader import FixedActionClassificationLoader, action_ids

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('loader_test.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class LoaderTester:
    """Comprehensive tester for the action classification loader"""
    
    def __init__(self, split='train', subset='tiny'):
        self.split = split
        self.subset = subset
        self.loader = None
        self.test_results = {
            'total_samples': 0,
            'successful_samples': 0,
            'failed_samples': 0,
            'errors': [],
            'class_distribution': Counter(),
            'frame_shapes': [],
            'processing_times': [],
            'video_info': defaultdict(list)
        }
        
    def initialize_loader(self):
        """Initialize the loader with proper error handling"""
        try:
            logger.info(f"Initializing loader for {self.split} split, {self.subset} subset...")
            self.loader = FixedActionClassificationLoader(
                split=self.split,
                subset=self.subset,
                work_memory_length=16,
                work_memory_sample_rate=1,
                cache_dir="/tmp/video_cache_test",
                max_cache_size=5
            )
            
            # Get dataset info
            info = self.loader.get_dataset_info()
            logger.info(f"Loader initialized successfully: {info}")
            self.test_results['total_samples'] = info['total_samples']
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize loader: {e}")
            logger.error(traceback.format_exc())
            return False
    
    def test_single_sample(self, index: int) -> Tuple[bool, Dict[str, Any]]:
        """Test a single sample from the dataset"""
        sample_info = {
            'index': index,
            'success': False,
            'error': None,
            'processing_time': 0,
            'frames_shape': None,
            'target': None,
            'action_class': None,
            'video_name': None
        }
        
        try:
            start_time = time.time()
            
            # Get the sample
            frames, target = self.loader[index]
            
            processing_time = time.time() - start_time
            sample_info['processing_time'] = processing_time
            sample_info['frames_shape'] = frames.shape
            sample_info['target'] = target
            sample_info['success'] = True
            
            # Get additional info from dataset
            if index < len(self.loader.dataset):
                video_name, track_id, action_start, action_end, action_class = self.loader.dataset[index]
                sample_info['video_name'] = video_name
                sample_info['action_class'] = action_class
                sample_info['track_id'] = track_id
                sample_info['action_start'] = action_start
                sample_info['action_end'] = action_end
            
            logger.info(f"Sample {index}: SUCCESS - Shape: {frames.shape}, Target: {target}, Time: {processing_time:.2f}s")
            
        except Exception as e:
            sample_info['error'] = str(e)
            sample_info['success'] = False
            logger.error(f"Sample {index}: FAILED - {e}")
            
        return sample_info['success'], sample_info
    
    def test_all_samples(self, max_samples: int = None):
        """Test all samples in the dataset"""
        if not self.loader:
            logger.error("Loader not initialized")
            return
        
        total_samples = len(self.loader)
        test_samples = min(max_samples, total_samples) if max_samples else total_samples
        
        logger.info(f"Testing {test_samples} samples out of {total_samples} total samples...")
        
        for i in range(test_samples):
            success, sample_info = self.test_single_sample(i)
            
            # Update test results
            if success:
                self.test_results['successful_samples'] += 1
                self.test_results['frame_shapes'].append(sample_info['frames_shape'])
                self.test_results['processing_times'].append(sample_info['processing_time'])
                
                if sample_info['action_class']:
                    self.test_results['class_distribution'][sample_info['action_class']] += 1
                
                if sample_info['video_name']:
                    self.test_results['video_info'][sample_info['video_name']].append({
                        'index': i,
                        'track_id': sample_info.get('track_id'),
                        'action_class': sample_info['action_class'],
                        'processing_time': sample_info['processing_time']
                    })
            else:
                self.test_results['failed_samples'] += 1
                self.test_results['errors'].append({
                    'index': i,
                    'error': sample_info['error']
                })
            
            # Progress update every 10 samples
            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i + 1}/{test_samples} samples tested")
    
    def test_data_consistency(self):
        """Test data consistency and validate shapes"""
        if not self.loader:
            return
        
        logger.info("Testing data consistency...")
        
        # Check frame shapes consistency
        frame_shapes = self.test_results['frame_shapes']
        if frame_shapes:
            unique_shapes = set(str(shape) for shape in frame_shapes)
            logger.info(f"Unique frame shapes found: {unique_shapes}")
            
            # Check if all shapes match expected format
            expected_shape = (16, 3, 224, 224)  # work_memory_length, channels, height, width
            correct_shapes = sum(1 for shape in frame_shapes if shape == expected_shape)
            logger.info(f"Shapes matching expected {expected_shape}: {correct_shapes}/{len(frame_shapes)}")
        
        # Check target values
        targets = [sample['target'] for sample in self.test_results['video_info'].values() 
                 for sample in sample if 'target' in sample]
        if targets:
            unique_targets = set(targets)
            logger.info(f"Unique target values: {unique_targets}")
            logger.info(f"Target range: {min(targets)} to {max(targets)}")
    
    def test_error_handling(self):
        """Test error handling with invalid inputs"""
        if not self.loader:
            return
        
        logger.info("Testing error handling...")
        
        # Test with invalid index
        try:
            invalid_frames, invalid_target = self.loader[len(self.loader)]
            logger.warning("Expected error for invalid index, but got result")
        except Exception as e:
            logger.info(f"Correctly handled invalid index: {e}")
        
        # Test with negative index
        try:
            invalid_frames, invalid_target = self.loader[-1]
            logger.warning("Expected error for negative index, but got result")
        except Exception as e:
            logger.info(f"Correctly handled negative index: {e}")
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive test report"""
        report = {
            'test_summary': {
                'total_samples': self.test_results['total_samples'],
                'successful_samples': self.test_results['successful_samples'],
                'failed_samples': self.test_results['failed_samples'],
                'success_rate': self.test_results['successful_samples'] / max(1, self.test_results['total_samples']) * 100
            },
            'performance_metrics': {
                'avg_processing_time': np.mean(self.test_results['processing_times']) if self.test_results['processing_times'] else 0,
                'min_processing_time': np.min(self.test_results['processing_times']) if self.test_results['processing_times'] else 0,
                'max_processing_time': np.max(self.test_results['processing_times']) if self.test_results['processing_times'] else 0,
                'std_processing_time': np.std(self.test_results['processing_times']) if self.test_results['processing_times'] else 0
            },
            'data_analysis': {
                'class_distribution': dict(self.test_results['class_distribution']),
                'unique_frame_shapes': list(set(str(shape) for shape in self.test_results['frame_shapes'])),
                'videos_processed': len(self.test_results['video_info'])
            },
            'errors': self.test_results['errors'][:10]  # First 10 errors
        }
        
        return report
    
    def save_visualization(self, output_dir: str = "test_results"):
        """Save visualization of test results"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Class distribution plot
        if self.test_results['class_distribution']:
            plt.figure(figsize=(12, 6))
            classes = list(self.test_results['class_distribution'].keys())
            counts = list(self.test_results['class_distribution'].values())
            
            plt.subplot(1, 2, 1)
            plt.bar(classes, counts)
            plt.title('Class Distribution')
            plt.xlabel('Action Class')
            plt.ylabel('Count')
            plt.xticks(rotation=45)
            
            # Processing time distribution
            plt.subplot(1, 2, 2)
            plt.hist(self.test_results['processing_times'], bins=20, alpha=0.7)
            plt.title('Processing Time Distribution')
            plt.xlabel('Time (seconds)')
            plt.ylabel('Frequency')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'test_analysis.png'), dpi=150, bbox_inches='tight')
            plt.close()
        
        # Save detailed results
        with open(os.path.join(output_dir, 'test_results.json'), 'w') as f:
            json.dump(self.generate_report(), f, indent=2)
        
        logger.info(f"Visualization saved to {output_dir}/")
    
    def cleanup(self):
        """Clean up resources"""
        if self.loader:
            self.loader.cleanup()
            logger.info("Loader cleaned up")

def main():
    """Main testing function"""
    parser = argparse.ArgumentParser(description='Test FixedActionClassificationLoader')
    parser.add_argument('--split', default='train', help="Dataset split: train or val")
    parser.add_argument('--subset', default='tiny', help="Subset name (e.g., tiny)")
    parser.add_argument('--max_samples', type=int, default=0, help="Number of samples to test (0 or <=0 means all)")
    args = parser.parse_args()

    logger.info("Starting Action Classification Loader Test")
    logger.info("=" * 50)
    
    # Initialize tester
    tester = LoaderTester(split=args.split, subset=args.subset)
    
    try:
        # Initialize loader
        if not tester.initialize_loader():
            logger.error("Failed to initialize loader. Exiting.")
            return
        
        # Test samples (0 or <=0 means test all)
        max_samples = None if args.max_samples is None or args.max_samples <= 0 else args.max_samples
        tester.test_all_samples(max_samples=max_samples)
        
        # Test data consistency
        tester.test_data_consistency()
        
        # Test error handling
        tester.test_error_handling()
        
        # Generate and display report
        report = tester.generate_report()
        
        logger.info("=" * 50)
        logger.info("TEST RESULTS SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Total samples tested: {report['test_summary']['total_samples']}")
        logger.info(f"Successful samples: {report['test_summary']['successful_samples']}")
        logger.info(f"Failed samples: {report['test_summary']['failed_samples']}")
        logger.info(f"Success rate: {report['test_summary']['success_rate']:.2f}%")
        logger.info(f"Average processing time: {report['performance_metrics']['avg_processing_time']:.2f}s")
        logger.info(f"Class distribution: {report['data_analysis']['class_distribution']}")
        
        if report['errors']:
            logger.warning(f"First few errors: {report['errors']}")
        
        # Save visualization
        tester.save_visualization()
        
        logger.info("Test completed successfully!")
        
    except Exception as e:
        logger.error(f"Test failed with error: {e}")
        logger.error(traceback.format_exc())
    
    finally:
        # Cleanup
        tester.cleanup()

if __name__ == "__main__":
    main()
