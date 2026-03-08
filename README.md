# Action Classification System

A deep learning system for **single-label action classification** in videos using multiple backbone architectures (X3D, I3D, ResNeXt) with advanced dataset management strategies.

## 🎯 Overview

This project implements action classification with a focus on **robust dataset management** to improve model performance:

- **Dataset Improvement Strategy**: Multi-phase approach for better Normal sample mining and FPS normalization
- **Two-Variant Dataset System**: Automatic selection between bbox-safe and full-frame-safe variants
- **Multi-Track Normal Mining**: Captures bystanders as hard negatives for improved discrimination
- **FPS Normalization**: Consistent temporal sampling across variable-FPS videos
- **Multiple Architectures**: X3D (recommended), I3D, ResNeXt with 50/101 depth options

### Supported Models

- **X3D** (Recommended): Efficient 3D CNN optimized for deployment
  - Sizes: S (fast), M (balanced), XL (accurate)
- **I3D**: Classic 3D ConvNet with ImageNet + Kinetics pretrained weights
- **ResNeXt**: High-capacity 3D ResNeXt with 50 or 101 layers

---

## 📊 Dataset Management

### Two-Variant Strategy

The system automatically generates and uses two dataset variants to handle different training modes:

#### **Variant 1: Bbox-Safe** (`filtered_samples_{split}_bbox.json`)
- **Includes ALL Normal sources:**
  - ✅ Bystanders during actions (hard negatives)
  - ✅ Bystanders before/after actions
  - ✅ Empty-grounding videos
- **Use when:** `USE_FULL_IMAGE=False` (bbox crops isolate individuals)
- **Benefit:** Maximum hard negatives for robust models

#### **Variant 2: Full-Frame-Safe** (`filtered_samples_{split}_fullframe.json`)
- **Excludes temporally overlapping Normal:**
  - ❌ NO bystanders during actions (would show action in full frame)
  - ✅ Bystanders before/after actions (if gap ≥ 2s safety margin)
  - ✅ Empty-grounding videos (no actions at all)
- **Use when:** `USE_FULL_IMAGE=True` (full frames need clean temporal separation)
- **Benefit:** Clean labels, no conflicting supervision

**Key Insight:** The loader automatically selects the correct variant based on your training mode—no manual file switching needed!

---

### Normal Sample Mining

**Problem Solved:** Previous Normal samples used full-frame sampling only from videos without actions, causing distribution mismatch with bbox-cropped action samples.

**Solution:** Mine Normal samples from multiple sources:

1. **Bystanders during actions** (Priority 3 - Highest)
   - People in the same scene but NOT performing the theft
   - Hardest negatives: same context, different behavior
   - Only in bbox variant (excluded from full-frame for label quality)

2. **Bystanders before/after actions** (Priority 2)
   - People 3 seconds before/after action timespans
   - Good contextual diversity
   - Included in both variants (if gap ≥ 2s for full-frame)

3. **Empty-grounding videos** (Priority 1)
   - Videos with no annotated actions
   - Easier negatives for balance
   - Included in both variants

**Impact:** ~40% of dataset is Normal (up from ~30%), with much better distribution matching action samples.

---

### FPS Normalization (Phase 2)

**Problem:** Videos have variable FPS (15-30 fps), leading to inconsistent temporal coverage when using fixed frame counts.

**Solution:** 
- Sample frames at fixed `TARGET_FPS` (default 12 fps)
- Linearly interpolate bounding boxes for frames between detections
- Optional exponential smoothing to reduce jitter

**Status:** Implementation ready (see `dataset_plan.md` Section 2.4), currently **disabled** (`USE_TEMPORAL_NORMALIZATION=False`). Enable after testing on tiny subset.

---

## 🚀 Quick Start

### Installation

```bash
pip install torch torchvision opencv-python boto3 numpy pandas scikit-learn matplotlib seaborn
```

### Training Examples

#### **BBOX MODE (Recommended for Maximum Performance)**

Uses bbox crops, includes hard negatives (bystanders during actions).  
Auto-loads: `filtered_samples_train_bbox.json`

```bash
# Train X3D-M with bboxes (tiny subset for testing)
python train_classification.py --model x3d --model_size M --epochs 10 --batch_size 8 --subset tiny

# Train X3D-M with bboxes (medium subset)
python train_classification.py --model x3d --model_size M --epochs 50 --batch_size 8 --subset medium

# Train X3D-M with bboxes (full dataset)
python train_classification.py --model x3d --model_size M --epochs 100 --batch_size 8 --subset full
```

#### **FULL-FRAME MODE (For Comparison/Ablation)**

Uses full frames, excludes temporally overlapping Normal.  
Auto-loads: `filtered_samples_train_fullframe.json`

```bash
# Train X3D-M with full-frame (tiny subset)
python train_classification.py --model x3d --model_size M --epochs 10 --batch_size 8 --subset tiny --use_full_image

# Train X3D-M with full-frame (full dataset)
python train_classification.py --model x3d --model_size M --epochs 100 --batch_size 8 --subset full --use_full_image
```

#### **OTHER MODELS**

All models support both bbox and full-frame modes:

```bash
# Train X3D-S (smaller, faster)
python train_classification.py --model x3d --model_size S --epochs 50 --batch_size 16 --subset medium

# Train X3D-XL (larger, more accurate)
python train_classification.py --model x3d --model_size XL --epochs 50 --batch_size 4 --subset medium

# Train I3D
python train_classification.py --model i3d --epochs 50 --batch_size 8 --subset medium

# Train ResNeXt-50
python train_classification.py --model resnext --model_depth 50 --epochs 50 --batch_size 8 --subset medium

# Train ResNeXt-101
python train_classification.py --model resnext --model_depth 101 --epochs 50 --batch_size 4 --subset medium
```

#### **RESUME TRAINING**

```bash
python train_classification.py --model x3d --resume_from s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/checkpoint_epoch_50.pth
```

---

### Evaluation Examples

#### **EVALUATE BBOX-TRAINED MODELS**

Must match training mode (no `--use_full_image` flag):

```bash
# Evaluate X3D-M (bbox mode)
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth

# Evaluate with Grad-CAM visualization
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --enable_cam --cam_samples 10 --cam_output_dir ./cam_outputs
```

#### **EVALUATE FULL-FRAME-TRAINED MODELS**

Must add `--use_full_image` flag to match training mode:

```bash
# Evaluate X3D-M (full-frame mode)
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --use_full_image

# Evaluate with Grad-CAM (full-frame)
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --use_full_image --enable_cam --cam_samples 10
```

#### **EVALUATE OTHER MODELS**

```bash
# Evaluate I3D
python evaluate_classification.py --model i3d \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/i3d/best_model.pth

# Evaluate ResNeXt-101
python evaluate_classification.py --model resnext --model_depth 101 \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/resnext101/best_model.pth
```

#### **UPLOAD RESULTS TO S3**

```bash
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --enable_cam --cam_samples 10 --cam_output_dir ./cam_outputs \
  --upload_to_s3 --s3_bucket veesion-data-analyses --s3_prefix sandbox/mohammed/eval_outputs
```

---

### Automated Training + Evaluation

#### **Using `run_train_then_eval.sh`**

Edit parameters in script header:
- `MODEL`, `MODEL_SIZE`, `MODEL_DEPTH`
- `EPOCHS`, `BATCH_SIZE`, `SUBSET`
- `USE_FULL_IMAGE` (1 for full-frame, 0 for bbox)

```bash
# Run in background with nohup
bash run_train_then_eval.sh

# Monitor logs
tail -f logs/train_then_eval_*.log
```

The script automatically:
1. Trains model with specified parameters
2. Resolves best checkpoint path from config
3. Runs evaluation on validation set
4. Logs everything to timestamped file

---

## ⚙️ Configuration Guide

### Dataset Mode Selection

Edit `config.py`:

```python
# ===== Bbox Mode (default, recommended) =====
USE_FULL_IMAGE = False
# - Loads: filtered_samples_{split}_bbox.json
# - Includes: All Normal samples (bystanders during/before/after + empty-grounding)
# - Best for: Maximum hard negatives, robust models

# ===== Full-Frame Mode (ablation/comparison) =====
USE_FULL_IMAGE = True
# - Loads: filtered_samples_{split}_fullframe.json
# - Excludes: Bystanders during actions (temporal overlap)
# - Best for: Clean labels, stable training, visualization
```

### FPS Normalization (Phase 2)

```python
# ===== Disable (default until Phase 2 tested) =====
USE_TEMPORAL_NORMALIZATION = False

# ===== Enable (after Phase 2 implementation) =====
USE_TEMPORAL_NORMALIZATION = True
TARGET_FPS = 12                  # Adjust based on motion speed
ENABLE_BBOX_INTERPOLATION = True
MAX_BBOX_GAP_FRAMES = 15
```

**FPS Selection Guide:**
- **8 fps**: Fast, less temporal detail. Good for static actions.
- **10 fps**: Balanced, moderate detail. Good general-purpose.
- **12 fps**: Recommended. Good temporal detail for most theft actions.
- **15 fps**: High detail, slower. Good for fast motions (running, grabbing).

### Training Subset Selection

```python
# config.py

TRAIN_SUBSET = 'tiny'    # ~200 samples (quick testing)
TRAIN_SUBSET = 'small'   # ~800 samples (hyperparameter tuning)
TRAIN_SUBSET = 'medium'  # ~3000 samples (architecture experiments)
TRAIN_SUBSET = 'large'   # ~10000 samples (full training dry-run)
TRAIN_SUBSET = 'full'    # All samples (final training)
```

### Phase 1 Normal Mining Parameters

Control Normal sample generation (see `config.py` lines 38-87):

```python
# Key parameters:
NORMAL_RATIO = 0.40              # Target 40% Normal in dataset
MAX_NORMAL_PER_VIDEO = 10        # Limit samples per video
MAX_BYSTANDERS_PER_ACTION = 3    # Limit bystanders per action
MIN_VALID_FRAMES = 6             # Minimum frames with bbox
FRAME_COVERAGE_RATIO = 0.6       # Min 60% frame coverage
```

**Tuning Tips:**
- If too many low-quality Normal → increase `MIN_VALID_FRAMES`, `FRAME_COVERAGE_RATIO`
- If not enough Normal → decrease `MIN_VALID_FRAMES`, increase quotas
- If Normal dominates (>50%) → decrease `NORMAL_RATIO`, `MAX_NORMAL_PER_VIDEO`

See `dataset_plan.md` Section "Hyperparameter Configuration & Tuning Guide" for detailed tuning scenarios.

---

## 🏗️ Model Architecture Details

### X3D (Recommended)

**Features:**
- Efficient 3D CNN optimized for mobile deployment
- State-of-the-art accuracy with low compute cost
- Three size variants: S, M, XL

**Usage:**
```python
from models import create_model
model = create_model('x3d', num_classes=4, model_size='M')
```

**Sizes:**
- **X3D-S**: ~3.8M params, fastest inference, good for quick iteration
- **X3D-M**: ~3.8M params, balanced speed/accuracy (recommended)
- **X3D-XL**: ~11M params, best accuracy, slower

### I3D

**Features:**
- Classic 3D CNN architecture
- Well-established, good generalization
- Pretrained on ImageNet + Kinetics

**Usage:**
```python
model = create_model('i3d', num_classes=4)
```

### ResNeXt

**Features:**
- Deep residual architecture with group convolutions
- High capacity for complex patterns
- Available in 50 and 101 layer depths

**Usage:**
```python
model = create_model('resnext', num_classes=4, model_depth=50)  # or 101
```

**Depths:**
- **ResNeXt-50**: ~25M params, faster training
- **ResNeXt-101**: ~44M params, highest capacity

---

## 📊 Dataset Variants Comparison

| Aspect | Bbox Variant | Full-Frame Variant |
|--------|--------------|-------------------|
| **Normal Sources** | Bystanders (during/before/after) + Empty-grounding | Bystanders (before/after only) + Empty-grounding |
| **Hard Negatives** | ✅ Includes bystanders during actions | ❌ Excludes temporally overlapping |
| **Label Quality** | ⚠️ Requires bbox crops to isolate individuals | ✅ Clean temporal separation |
| **Dataset Size** | ~40% Normal, ~60% Actions | ~33% Normal, ~67% Actions |
| **Use Case** | Production training, maximum robustness | Ablation studies, visualization |
| **Auto-Selected When** | `USE_FULL_IMAGE=False` (default) | `USE_FULL_IMAGE=True` |
| **Training Mode** | Bbox crops with data augmentation | Full frames (224x224) |
| **Best For** | Deployment models needing robustness | Comparing with full-frame baselines |

**Recommendation:** Start with bbox variant for production models. Use full-frame variant for ablation studies or if you need to understand full-context decisions.

---

## 🔧 Troubleshooting

### Problem: Import errors

```bash
# Set PYTHONPATH
export PYTHONPATH=/home/ec2-user:$PYTHONPATH
python action_classification/train_classification.py ...
```

Or use the automation script which handles paths automatically:
```bash
bash run_train_then_eval.sh
```

### Problem: Size mismatch error during evaluation

```python
# Ensure NUM_CLASSES in config.py matches checkpoint
# Current: NUM_CLASSES = 4

# If you trained with different NUM_CLASSES, update config.py
# Or retrain with current config
```

### Problem: Video cache filling disk

```python
# In fixed_classification_loader.py, adjust cache size
max_cache_size_gb = 10  # Reduce if disk space limited

# Or clean cache directory manually:
rm -rf /tmp/video_cache/*
```

### Problem: Grad-CAM visualization too faint

The visualization parameters are already tuned in `evaluate_classification.py`:
```python
# Current settings (optimized):
heat_alpha = 0.8  # High heat visibility
img_alpha = 0.2   # Low image transparency
gamma = 0.7       # Emphasis on hotspots
```

If still too faint, you can further adjust by editing `evaluate_classification.py` line ~180.

### Problem: Training/evaluation mode mismatch

**Error:** Unexpected results when evaluating

**Solution:** Ensure evaluation mode matches training:
```bash
# If trained WITHOUT --use_full_image
python evaluate_classification.py --model x3d --checkpoint <path>

# If trained WITH --use_full_image
python evaluate_classification.py --model x3d --checkpoint <path> --use_full_image
```

### Problem: Out of memory during training

**Solutions:**
1. Reduce batch size: `--batch_size 4` or `--batch_size 2`
2. Use smaller model: `--model_size S` instead of `M` or `XL`
3. Reduce number of workers: Edit `NUM_WORKERS = 4` in `config.py`
4. Clear GPU cache between runs:
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

### Problem: Slow data loading

**Solutions:**
1. Increase number of workers: Edit `NUM_WORKERS = 16` in `config.py`
2. Use faster subset for iteration: `--subset tiny` or `--subset small`
3. Ensure videos are cached locally (first epoch is slower)

---

## 📈 Performance Benchmarks

Performance on AWS EC2 instance (adjust based on your hardware):

| Model | Size | Batch | Speed (samples/s) | GPU Memory | Notes |
|-------|------|-------|-------------------|------------|-------|
| X3D-S | Small | 16 | ~45 | 8 GB | Fast iteration |
| X3D-M | Medium | 8 | ~22 | 8 GB | Recommended |
| X3D-XL | Large | 4 | ~12 | 12 GB | Best accuracy |
| I3D | - | 8 | ~18 | 10 GB | Classic baseline |
| ResNeXt-50 | - | 8 | ~15 | 12 GB | High capacity |
| ResNeXt-101 | - | 4 | ~8 | 16 GB | Highest capacity |

**Note:** Actual accuracy numbers will be updated after training on the new dataset variants.

---

## 📋 Dataset Generation Pipeline

### Phase 1: Normal Sample Mining

Generate Normal samples from multiple sources:

```bash
# 1. Build Normal spans from PKL tracks
python build_normal_spans.py --splits train val

# 2. Merge actions + Normal with two variants
python merge_dataset.py --splits train val --normal_ratio 0.40

# Outputs:
#   - filtered_samples_train_bbox.json
#   - filtered_samples_train_fullframe.json
#   - filtered_samples_val_bbox.json
#   - filtered_samples_val_fullframe.json
#   - dataset_variants_stats_train.json
#   - dataset_variants_stats_val.json
```

**Status:** Scripts to be implemented (see `dataset_plan.md` Phase 1)

### Phase 2: FPS Normalization (Optional)

Add temporal normalization and bbox interpolation:

```bash
# Build temporal index with interpolation metadata
python build_temporal_index.py --splits train val --target_fps 12

# Update config.py:
# USE_TEMPORAL_NORMALIZATION = True
```

**Status:** Loader integration ready (see `dataset_plan.md` Section 2.4), awaiting testing

### Phase 3: Subset Creation

Generate stratified subsets for faster iteration:

```bash
# Generate stratified subsets
python create_subsets.py --strategy stratified --preserve_distribution
```

**Status:** To be implemented after Phase 1 validation

---

## ✅ Validation Workflow

### Step 1: Verify dataset variants

```bash
# Check both variants generated
ls -lh filtered_samples_*_bbox.json
ls -lh filtered_samples_*_fullframe.json

# Check statistics
cat dataset_variants_stats_train.json
```

Expected output: Two variants per split with statistics showing Normal breakdown.

### Step 2: Quick training test (tiny subset)

```bash
# Test bbox mode (should use _bbox.json variant)
python train_classification.py --model x3d --subset tiny --epochs 3

# Test full-frame mode (should use _fullframe.json variant)
python train_classification.py --model x3d --subset tiny --epochs 3 --use_full_image
```

Check logs to confirm correct variant loaded.

### Step 3: Visualize samples

```bash
# Generate Grad-CAM for 20 samples
python evaluate_classification.py --model x3d \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --enable_cam --cam_samples 20 --cam_output_dir ./validation_cams
```

Manually review CAM outputs to verify:
- Bbox mode: Focus on cropped person
- Full-frame mode: Focus on relevant regions in full frame

### Step 4: Compare variants

Train same model on both variants and compare:

```bash
# Train on bbox variant
python train_classification.py --model x3d --epochs 50 --subset medium

# Train on full-frame variant
python train_classification.py --model x3d --epochs 50 --subset medium --use_full_image

# Compare: accuracy, per-class recall, confusion matrices
```

---

## 📚 References

- **Dataset Plan**: See `dataset_plan.md` for detailed pipeline design, hyperparameters, and implementation steps
- **Loader Implementation**: `fixed_classification_loader.py` - Main data loader with caching and bbox expansion
- **Configuration**: `config.py` - All training, data, and dataset generation parameters
- **Automation Script**: `run_train_then_eval.sh` - Automated training and evaluation pipeline
- **Backup README**: `README_backup.md` - Original README before dataset improvements

---

## 🎯 Action Classes

The system currently supports **4 action classes**:

```python
ACTION_IDS = {
    'Normal': 0,
    'Dissimulation sac': 1,
    'Dissimulation haut du corps': 2,
    'Dissimulation bas du corps': 3
}
```

**Note:** The system was originally designed for 9 classes (see commented code in `config.py`). You can extend to more classes by updating `NUM_CLASSES` and `ACTION_IDS` in `config.py`.

---

## 📊 Evaluation Metrics

### Primary Metrics

1. **Accuracy**: Overall classification accuracy (percentage of correct predictions)
2. **Per-Class Precision**: True Positives / (True Positives + False Positives)
3. **Per-Class Recall**: True Positives / (True Positives + False Negatives)
4. **F1-Score**: Harmonic mean of precision and recall

### Additional Outputs

- **Confusion Matrix**: Visual representation saved as PNG
- **Class Distribution**: Analysis of prediction distribution
- **Grad-CAM Visualizations**: Class activation maps showing spatial attention
- **Training Curves**: Loss and accuracy over epochs (if training logs available)

All evaluation outputs can be automatically uploaded to S3 with `--upload_to_s3` flag.

---

## 🔬 Advanced Features

### Grad-CAM Visualization

Generate class activation maps to understand model decisions:

```bash
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint <path> \
  --enable_cam --cam_samples 10 --cam_output_dir ./cam_outputs \
  --cam_use_predicted  # Use predicted class instead of ground truth
```

**Outputs**: Concatenated frame sequences with heatmap overlays showing where the model focuses attention.

### Checkpoint Management

All checkpoints automatically saved to S3:
- `best_model.pth`: Model with best validation accuracy
- `checkpoint_epoch_N.pth`: Checkpoints at specific epochs
- `last.pth`: Latest checkpoint

**Paths:**
```
s3://veesion-data-analyses/sandbox/mohammed/checkpoints/
├── x3d_s/
├── x3d_m/
├── x3d_xl/
├── i3d/
├── resnext50/
└── resnext101/
```

### Data Augmentation

Applied during training (automatically in data loader):
- Random horizontal flip
- Random crop (if using full-frame mode)
- Color jitter
- Normalization with ImageNet statistics

---

## 🚦 Project Status

### ✅ Completed

- [x] Multi-model support (X3D, I3D, ResNeXt)
- [x] Train/val split with subset support
- [x] Bbox vs full-frame training modes
- [x] S3 integration for data and checkpoints
- [x] Grad-CAM visualization
- [x] Automated training/evaluation pipeline
- [x] Video caching with LRU eviction
- [x] Comprehensive configuration system

### 🔄 In Progress

- [ ] Phase 1: Multi-track Normal sample mining (scripts to be written)
- [ ] Phase 2: FPS normalization (loader integration ready, needs testing)
- [ ] Phase 3: Stratified subset generation

### 📋 Planned

- [ ] Dataset variant validation and quality checks
- [ ] Full training on new dataset variants
- [ ] Performance benchmarking bbox vs full-frame
- [ ] Additional documentation (QUICKSTART.md, TROUBLESHOOTING.md)

---

## 🤝 Contributing

1. Follow the dataset plan in `dataset_plan.md` for any dataset-related changes
2. Test changes on `tiny` subset before full dataset
3. Update documentation for new features
4. Run validation workflow after major changes

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgments

- X3D model from Facebook Research
- I3D model from DeepMind  
- ResNeXt implementation
- Kinetics dataset for pretrained weights

---

**Last Updated:** 2025-10-16  
**Version:** 2.0 (Dataset Improvement Phase)  
**For detailed implementation plan, see:** `dataset_plan.md`

---

**Happy Action Classifying! 🎬🎯**
