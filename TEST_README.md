# Action Classification Loader Testing

This directory contains comprehensive testing scripts for the `FixedActionClassificationLoader` to verify that data loading, frame processing, and error handling work correctly.

## Test Scripts

### 1. `simple_test.py` - Quick Basic Test
- **Purpose**: Quick validation of basic loader functionality
- **What it tests**: 
  - Loader initialization
  - First 10 samples loading
  - Frame shapes and targets
  - Error handling
- **Usage**: `python simple_test.py`
- **Best for**: Quick verification that the loader works

### 2. `validate_data.py` - Data Integrity Validation
- **Purpose**: Comprehensive data validation and integrity checks
- **What it tests**:
  - Dataset integrity
  - Frame shape consistency
  - Target value validity
  - Data consistency across samples
  - Edge cases and error handling
- **Usage**: `python validate_data.py`
- **Best for**: Ensuring data quality and consistency

### 3. `test_loader.py` - Comprehensive Test Suite
- **Purpose**: Full-featured testing with detailed reporting
- **What it tests**:
  - All samples in dataset (configurable limit)
  - Performance metrics
  - Class distribution analysis
  - Error tracking and reporting
  - Visualization generation
- **Usage**: `python test_loader.py`
- **Best for**: Complete validation and analysis

### 4. `run_tests.py` - Test Runner
- **Purpose**: Easy execution of all tests with options
- **Usage**: 
  - `python run_tests.py` - Run all tests
  - `python run_tests.py --test simple` - Run only simple test
  - `python run_tests.py --test validate` - Run only validation test
  - `python run_tests.py --test detailed` - Run only comprehensive test

## Quick Start

1. **Basic Test** (recommended first):
   ```bash
   cd /home/ec2-user/action_detection/action_classification
   python simple_test.py
   ```

2. **Full Validation**:
   ```bash
   python run_tests.py --test all
   ```

3. **Data Integrity Check**:
   ```bash
   python validate_data.py
   ```

## What the Tests Check

### Data Loading
- ✅ Loader initializes correctly
- ✅ Dataset has expected number of samples
- ✅ Samples load without errors
- ✅ Frame shapes are correct (16, 3, 224, 224)
- ✅ Targets are valid integers

### Frame Processing
- ✅ Frames are properly cropped and resized
- ✅ Normalization is applied correctly
- ✅ No NaN or infinite values
- ✅ Frame values are in expected range

### Error Handling
- ✅ Invalid indices are handled gracefully
- ✅ Missing data doesn't crash the loader
- ✅ Network errors are handled properly

### Data Consistency
- ✅ All samples have consistent frame shapes
- ✅ Target values are within valid range
- ✅ Action classes are properly mapped
- ✅ Video metadata is accessible

## Expected Output

### Successful Test
```
============================================================
TESTING ACTION CLASSIFICATION LOADER
============================================================
1. Initializing loader...
   ✓ Loader initialized successfully!
   - Split: train
   - Subset: tiny
   - Total samples: 50
   - Unique videos: 25
   - Work memory length: 16

2. Testing first 10 samples...
   Sample  1: ✓ SUCCESS
     - Video: theft_fr-supeco-58000-st-exupery_2022-05-05_cam_19_17h48m19s_exploitable_sequence_0_split_0
     - Track ID: 1
     - Action: Normal (class 0)
     - Frames shape: torch.Size([16, 3, 224, 224])
     - Processing time: 2.34s
     - Time span: 1.20s - 3.45s
   ...

3. Test Results Summary:
   - Successful samples: 10
   - Failed samples: 0
   - Success rate: 100.0%
   - Average processing time: 2.15s
   - Correct shapes (16, 3, 224, 224): 10/10
```

### Failed Test
```
Sample  5: ✗ FAILED
     - Error: Failed to open video: /tmp/video_cache_test/video.mp4
```

## Troubleshooting

### Common Issues

1. **No samples found**: Check that `training_subsets.json` and `split_lookup.pkl` exist
2. **Video loading errors**: Check S3 credentials and network connectivity
3. **Shape errors**: Verify that the loader parameters match expected values
4. **Memory issues**: Reduce `max_cache_size` or test with fewer samples

### Debug Mode

For detailed debugging, modify the logging level in the test scripts:
```python
logging.basicConfig(level=logging.DEBUG)
```

## Test Results

Test results are saved to:
- `test_results/` directory (for comprehensive test)
- `loader_test.log` (for detailed logs)
- Console output for immediate feedback

## Requirements

- Python 3.7+
- PyTorch
- OpenCV
- Boto3
- Matplotlib (for visualization)
- NumPy
- Pandas

All dependencies should be available in your conda environment.
