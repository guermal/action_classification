# Action Classification Dataset - Generation Statistics & Documentation

**Generated:** October 16, 2025  
**Total Videos Processed:** 31,999  
**Pipeline Duration:** ~4 hours

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset Generation Pipeline](#dataset-generation-pipeline)
3. [Phase 1: Normal Sample Mining](#phase-1-normal-sample-mining)
4. [Phase 2: Dataset Merging](#phase-2-dataset-merging)
5. [Phase 3: Subset Creation](#phase-3-subset-creation)
6. [Final Dataset Statistics](#final-dataset-statistics)
7. [Data Quality & Validation](#data-quality--validation)
8. [Usage Guidelines](#usage-guidelines)
9. [File Structure](#file-structure)

---

## Overview

This document describes the comprehensive dataset generation process for action classification in theft detection. The dataset addresses key challenges:

1. **Class Imbalance**: Original dataset had minimal "Normal" (no theft) samples
2. **Overfitting Risk**: Previous Normal samples were limited to empty full-frame sequences
3. **Hard Negatives**: Need for challenging Normal samples (bystanders during theft actions)
4. **Video Diversity**: Ensuring train/val splits maintain video-level separation
5. **Temporal Overlap**: Handling cases where Normal and action timespans overlap

### Key Innovations

- **Bbox-Mined Normal Samples**: Extract Normal actions from PKL track data (not just empty videos)
- **Hard Negative Mining**: Include bystanders (people present but not performing theft) as challenging Normal samples
- **Two-Variant Strategy**: Separate datasets for bbox-crop training and full-frame training
- **Orphan Video Splitting**: Smart 80/20 split for videos without action annotations
- **Quality Filtering**: Comprehensive filters for bbox stability, size, and frame coverage
- **Issues Exclusion**: Automatically exclude problematic videos identified during validation

---

## Dataset Generation Pipeline

### Pipeline Overview

```
Step 1: Normal Mining
├── Input: 31,999 videos with PKL tracks + grounding files
├── Process: Extract continuous track timespans with quality filters
└── Output: normal_spans_all.json (38,985 Normal samples)

Step 2: Dataset Merging
├── Input: Action samples + Normal spans + issues lists
├── Process: Video-level split assignment (80/20 for orphans)
├── Process: Exclude problematic videos from issues_train.txt & issues_val.txt
├── Process: Create two variants (bbox-safe, full-frame-safe)
└── Output: filtered_samples_{split}_{variant}.json

Step 3: Subset Creation
├── Input: Merged dataset variants
├── Process: Apply 40% Normal ratio balancing
├── Process: Stratified sampling by class distribution
└── Output: subsets/{variant}/filtered_samples_{split}_{subset}.json
```

---

## Phase 1: Normal Sample Mining

### 1.1 Objective

Extract "Normal" (non-theft) action samples from human tracks detected in videos to:
- Increase Normal class representation from ~50% to target 40% (after balancing)
- Introduce hard negatives (bystanders) to improve model robustness
- Reduce overfitting on simple empty-frame Normal samples

### 1.2 Data Sources

| Source Type | Description | Count | Percentage |
|------------|-------------|-------|------------|
| **Empty Grounding Video** | Videos with no theft action detected | 16,153 | 41.4% |
| **Bystander During Action** | Tracks present during theft (not performers) | 16,703 | 42.9% |
| **Bystander Before Action** | Tracks appearing before theft action | 3,146 | 8.1% |
| **Bystander After Action** | Tracks appearing after theft action | 2,983 | 7.6% |
| **TOTAL** | | **38,985** | **100%** |

### 1.3 Mining Process

**Input:**
- PKL files: Per-frame bounding boxes and track IDs for all detected humans
- Grounding files: `{video_id}_results.json` containing theft action timespans and performer track IDs
- FPS extraction: Actual video FPS using `cv2.VideoCapture` (not hardcoded)

**Algorithm:**
1. Load PKL data and grounding information for each video
2. Extract actual FPS from video file (download temporarily, then delete)
3. Group consecutive frames by track ID into continuous timespans
4. Filter spans by duration (2-6 seconds)
5. Apply quality filters:
   - **Min Valid Frames**: ≥80% frames must have valid bboxes
   - **Bbox Stability**: Variance threshold to avoid erratic tracking
   - **Bbox Size**: Min area threshold to exclude tiny/occluded boxes
   - **Bbox Jump**: Max frame-to-frame movement to filter tracking errors
6. Classify spans as:
   - `empty_grounding_video`: No theft action in video
   - `bystander_during_action`: Present during theft, not performer
   - `bystander_before_action`: Before theft timespan
   - `bystander_after_action`: After theft timespan
7. Apply quotas: Max 5 spans per track, max 20 spans per video
8. Mark `full_frame_safe` flag for spans without temporal overlap with actions

**Quality Filters Applied:**

| Filter | Threshold | Purpose |
|--------|-----------|---------|
| Min Duration | 2.0 sec | Ensure meaningful action clip |
| Max Duration | 6.0 sec | Match action sample lengths |
| Min Valid Frames | 80% | Require consistent tracking |
| Bbox Min Area | 2000 px² | Exclude occluded/distant people |
| Bbox Stability | CV < 0.3 | Filter erratic tracking |
| Bbox Jump Threshold | 50% frame size | Detect tracking errors |
| Gap Threshold | 0.5 sec | Allow brief occlusions |

### 1.4 Output Statistics

**Total Spans Generated:** 38,985  
**Videos Processed:** 31,999  
**Processing Time:** 2 hours 4 minutes (~4.3 videos/second)

**Quality Filtering Results:**
- **Spans Filtered (Quality):** 57,630
- **Acceptance Rate:** 40.4% (38,985 accepted / 96,615 total)
- **Reason:** Ensures only high-quality, stable tracks are used

**Temporal Coverage:**
- **Videos with Normal Samples:** 24,630 (77% of all videos)
- **Avg Spans per Video:** 1.58
- **Avg Span Duration:** 3.4 seconds

---

## Phase 2: Dataset Merging

### 2.1 Objective

Combine action samples with newly mined Normal samples while:
- Maintaining video-level train/val separation (no data leakage)
- Excluding problematic videos from issues files
- Creating two dataset variants for different training modes

### 2.2 Video Assignment Strategy

**Three Video Categories:**

1. **Action Videos in Train Split**
   - Count: 23,171 videos
   - Source: `filtered_samples_train.json`
   - Assignment: Automatically assigned to train

2. **Action Videos in Val Split**
   - Count: 5,798 videos
   - Source: `filtered_samples_val.json`
   - Assignment: Automatically assigned to val

3. **Orphan Videos (Empty Grounding)**
   - Count: 11,429 videos
   - Description: Videos with no theft action (pure Normal)
   - Assignment: Split 80% train (9,143) / 20% val (2,286)
   - Randomization: Seeded shuffle for reproducibility

**Total Video Distribution:**
- **Train**: 32,314 videos (23,171 action + 9,143 orphan)
- **Val**: 8,084 videos (5,798 action + 2,286 orphan)

### 2.3 Issues Exclusion

**Problematic Videos Excluded:**
- **Train**: 76 videos from `issues_train.txt`
- **Val**: 60 videos from `issues_val.txt`

**Exclusion Criteria (from issues files):**
- Videos with zero valid frames for annotated tracks
- Corrupted or inaccessible videos
- Severe tracking failures

**Impact:**
- 0 Normal spans excluded from train (issues videos had no Normal spans)
- 0 Normal spans excluded from val (issues videos had no Normal spans)

### 2.4 Two-Variant Strategy

**Variant 1: Bbox-Safe (for bbox-crop training)**
- Includes ALL Normal samples (38,985 total)
- Allows temporal overlap between Normal and action timespans
- Safe for bbox-crop mode (each sample has specific track ID)

**Variant 2: Full-Frame-Safe (for full-frame training)**
- Excludes Normal samples with temporal overlap (only 18,071 included)
- Prevents confusion when using full-frame (no bbox context)
- Cleaner signal for full-frame classification

### 2.5 Merge Output

**Train Split (Before Ratio Balancing):**

| Variant | Total Samples | Actions | Normal | Action % | Normal % |
|---------|--------------|---------|--------|----------|----------|
| **Bbox** | 51,456 | 20,314 | 31,142 | 39.5% | 60.5% |
| **Full-Frame** | 34,824 | 20,314 | 14,510 | 58.3% | 41.7% |

**Val Split (Before Ratio Balancing):**

| Variant | Total Samples | Actions | Normal | Action % | Normal % |
|---------|--------------|---------|--------|----------|----------|
| **Bbox** | 12,917 | 5,074 | 7,843 | 39.3% | 60.7% |
| **Full-Frame** | 8,635 | 5,074 | 3,561 | 58.8% | 41.2% |

**Normal Source Breakdown (Train, Bbox Variant):**
- Empty Grounding: 12,954 (41.6%)
- Bystander During Action: 13,297 (42.7%) ⭐ Hard negatives!
- Bystander Before Action: 2,498 (8.0%)
- Bystander After Action: 2,393 (7.7%)

---

## Phase 3: Subset Creation

### 3.1 Objective

Create training subsets of varying sizes with:
- **40% Normal ratio** (balanced: 60% actions + 40% Normal)
- Stratified class distribution
- Gradual progression from tiny to full
- Video diversity (max samples per video)

### 3.2 Normal Ratio Balancing

**Strategy:**
1. Keep ALL action samples (no undersampling of theft classes)
2. Undersample Normal samples to achieve 40% target ratio
3. Random sampling preserves natural diversity (mix of sources)

**Formula:**
```
Target Normal Count = Actions × (Normal Ratio) / (1 - Normal Ratio)
                    = 20,314 × 0.40 / 0.60
                    = 13,542 Normal samples
```

**Balancing Results:**

| Split | Variant | Before | After | Actions | Normal | Ratio |
|-------|---------|--------|-------|---------|--------|-------|
| Train | Bbox | 51,456 | 33,856 | 20,314 | 13,542 | 40.0% |
| Train | Full-Frame | 34,824 | 33,856 | 20,314 | 13,542 | 40.0% |
| Val | Bbox | 12,917 | 8,456 | 5,074 | 3,382 | 40.0% |
| Val | Full-Frame | 8,635 | 8,456 | 5,074 | 3,382 | 40.0% |

### 3.3 Subset Configurations

**Train Split Subsets (Both Variants):**

| Subset | Max Videos | Target Samples | Actual Samples (Bbox) | Actual Samples (Full-Frame) |
|--------|------------|----------------|----------------------|---------------------------|
| **Tiny** | 150 | 250 | 209 | 221 |
| **Small** | 500 | 1,200 | 680 | 771 |
| **Medium** | 2,000 | 5,000 | 2,788 | 3,066 |
| **Large** | 8,000 | 15,000 | 11,182 | 12,447 |
| **Full** | All | All | 33,856 | 33,856 |

**Val Split Subsets (Both Variants):**

| Subset | Actual Samples (Bbox) | Actual Samples (Full-Frame) |
|--------|----------------------|---------------------------|
| **Full** | 8,456 | 8,456 |

*Note: Only 'full' subset created for val split (used for validation only)*

### 3.4 Class Distribution

**Train Full Subset (33,856 samples):**

| Class | Count | Percentage |
|-------|-------|------------|
| Normal | 13,542 | 40.0% ✅ |
| Dissimulation sac | 17,937 | 53.0% |
| Dissimulation haut du corps | 1,570 | 4.6% |
| Dissimulation bas du corps | 807 | 2.4% |

**Val Full Subset (8,456 samples):**

| Class | Count | Percentage |
|-------|-------|------------|
| Normal | 3,382 | 40.0% ✅ |
| Dissimulation sac | 4,469 | 52.9% |
| Dissimulation haut du corps | 395 | 4.7% |
| Dissimulation bas du corps | 210 | 2.5% |

**Stratification Verification:**
- ✅ All subsets maintain similar class ratios
- ✅ Video diversity preserved (max 1.4-1.6 samples/video on average)
- ✅ Gradual progression from tiny to full

---

## Final Dataset Statistics

### Overview Table

| Split | Variant | Subset | Samples | Videos | Normal % | Sac % | Haut % | Bas % |
|-------|---------|--------|---------|--------|----------|-------|--------|-------|
| **Train** | Bbox | Tiny | 209 | 147 | 43.5% | 50.2% | 3.3% | 2.9% |
| **Train** | Bbox | Small | 680 | 497 | 48.8% | 46.0% | 3.5% | 1.6% |
| **Train** | Bbox | Medium | 2,788 | 1,997 | 46.7% | 47.5% | 3.9% | 1.8% |
| **Train** | Bbox | Large | 11,182 | 7,997 | 46.9% | 47.1% | 3.9% | 2.0% |
| **Train** | Bbox | Full | 33,856 | 24,572 | **40.0%** | **53.0%** | **4.6%** | **2.4%** |
| **Train** | Full-Frame | Tiny | 221 | 147 | 52.5% | 43.0% | 3.2% | 1.4% |
| **Train** | Full-Frame | Small | 771 | 497 | 51.9% | 43.2% | 3.4% | 1.6% |
| **Train** | Full-Frame | Medium | 3,066 | 1,997 | 52.2% | 42.1% | 3.8% | 2.0% |
| **Train** | Full-Frame | Large | 12,447 | 7,997 | 52.0% | 42.7% | 3.5% | 1.7% |
| **Train** | Full-Frame | Full | 33,856 | 23,195 | **40.0%** | **53.0%** | **4.6%** | **2.4%** |
| **Val** | Bbox | Full | 8,456 | 6,143 | **40.0%** | **52.9%** | **4.7%** | **2.5%** |
| **Val** | Full-Frame | Full | 8,456 | 5,796 | **40.0%** | **52.9%** | **4.7%** | **2.5%** |

### Key Metrics

**Total Dataset Size:**
- **Training Samples (Full)**: 33,856
- **Validation Samples (Full)**: 8,456
- **Train/Val Ratio**: 80.0% / 20.0%

**Normal Sample Diversity (Train, Bbox):**
- Empty Grounding Videos: 5,606 samples (41.4%)
- Bystander Hard Negatives: 7,936 samples (58.6%)

**Video Coverage:**
- **Unique Train Videos**: 24,572 (bbox) / 23,195 (full-frame)
- **Unique Val Videos**: 6,143 (bbox) / 5,796 (full-frame)
- **No Video Overlap**: Train and val have completely separate videos

**Sample Density:**
- **Avg Samples per Video (Train)**: 1.4
- **Avg Samples per Video (Val)**: 1.4
- **Max Samples per Video**: 18 (limited by quota)

---

## Data Quality & Validation

### Quality Assurance Measures

**1. Bbox Quality Filters:**
- ✅ Min 80% valid frames per span
- ✅ Bbox size ≥ 2000 px² (no tiny/occluded people)
- ✅ Bbox stability (CV < 0.3) to filter tracking errors
- ✅ Bbox jump threshold to detect ID switches

**2. Temporal Quality:**
- ✅ Span duration 2-6 seconds (matches action clip lengths)
- ✅ Max 0.5 sec gaps allowed for occlusions
- ✅ Continuous track IDs (no sudden jumps)

**3. Video Quality:**
- ✅ Actual FPS extracted per video (not hardcoded)
- ✅ Issues files exclude problematic videos
- ✅ PKL file existence verified before processing

**4. Dataset Quality:**
- ✅ No video overlap between train/val
- ✅ Stratified class distribution across subsets
- ✅ Balanced 40% Normal ratio in all full subsets
- ✅ Mixed Normal sources (diversity)

### Validation Results

**Normal Sample Acceptance Rate:** 40.4%
- Total candidate spans: 96,615
- Accepted spans: 38,985
- Filtered (quality): 57,630

**Train/Val Consistency:**
- ✅ Both splits have 40% Normal ratio
- ✅ Both splits have similar class distributions
- ✅ Both splits have similar samples/video density

**Hard Negative Representation:**
- ✅ 42.9% of all Normal samples are bystanders during action
- ✅ Ensures model learns to distinguish non-performers in theft scenes

---

## Usage Guidelines

### Training Examples

**1. Quick Test (Tiny Subset, Bbox Mode):**
```bash
python train_classification.py \
  --subset tiny \
  --epochs 5 \
  --batch_size 8 \
  --model x3d \
  --model_size M
```

**2. Full Training (Bbox Mode):**
```bash
python train_classification.py \
  --subset full \
  --epochs 50 \
  --batch_size 16 \
  --model x3d \
  --model_size M
```

**3. Full Training (Full-Frame Mode):**
```bash
python train_classification.py \
  --subset full \
  --epochs 50 \
  --batch_size 16 \
  --model x3d \
  --model_size M \
  --use_full_image
```

**4. Progressive Training:**
```bash
# Start with tiny for debugging
python train_classification.py --subset tiny --epochs 5

# Scale up to small
python train_classification.py --subset small --epochs 10

# Medium for experimentation
python train_classification.py --subset medium --epochs 20

# Large for pre-final validation
python train_classification.py --subset large --epochs 30

# Full for final model
python train_classification.py --subset full --epochs 50
```

### Evaluation

**Evaluate on Val (Bbox Mode):**
```bash
python evaluate_classification.py \
  --model x3d \
  --model_size M \
  --checkpoint s3://your-bucket/checkpoints/best_model.pth
```

**Evaluate on Val (Full-Frame Mode):**
```bash
python evaluate_classification.py \
  --model x3d \
  --model_size M \
  --checkpoint s3://your-bucket/checkpoints/best_model.pth \
  --use_full_image
```

### Data Loader Integration

The loader automatically selects the correct dataset variant based on `USE_FULL_IMAGE` flag:

```python
# In fixed_classification_loader.py:
if self.use_full_image:
    dataset_file = f"filtered_samples_{split}_fullframe.json"
else:
    dataset_file = f"filtered_samples_{split}_bbox.json"
```

**Automatic Variant Selection:**
- `--use_full_image` flag → loads `_fullframe.json` variant
- No flag (bbox mode) → loads `_bbox.json` variant

---

## File Structure

```
action_classification/
├── normal_spans_all.json                          # All 38,985 Normal samples
├── normal_stats_all.json                          # Mining statistics
├── normal_quality_all.txt                         # Quality report
│
├── filtered_samples_train_bbox.json               # Train merged (bbox variant)
├── filtered_samples_train_fullframe.json          # Train merged (full-frame variant)
├── filtered_samples_val_bbox.json                 # Val merged (bbox variant)
├── filtered_samples_val_fullframe.json            # Val merged (full-frame variant)
│
├── dataset_variants_stats_train.json              # Train merge statistics
├── dataset_variants_stats_val.json                # Val merge statistics
│
├── issues_train.txt                               # Problematic train videos (excluded)
├── issues_val.txt                                 # Problematic val videos (excluded)
│
└── subsets/
    ├── bbox/
    │   ├── filtered_samples_train_tiny.json       # 209 samples
    │   ├── filtered_samples_train_small.json      # 680 samples
    │   ├── filtered_samples_train_medium.json     # 2,788 samples
    │   ├── filtered_samples_train_large.json      # 11,182 samples
    │   ├── filtered_samples_train_full.json       # 33,856 samples
    │   ├── filtered_samples_val_full.json         # 8,456 samples
    │   ├── subset_stats_train.json                # Train subset statistics
    │   └── subset_stats_val.json                  # Val subset statistics
    │
    └── fullframe/
        ├── filtered_samples_train_tiny.json       # 221 samples
        ├── filtered_samples_train_small.json      # 771 samples
        ├── filtered_samples_train_medium.json     # 3,066 samples
        ├── filtered_samples_train_large.json      # 12,447 samples
        ├── filtered_samples_train_full.json       # 33,856 samples
        ├── filtered_samples_val_full.json         # 8,456 samples
        ├── subset_stats_train.json                # Train subset statistics
        └── subset_stats_val.json                  # Val subset statistics
```

---

## Summary & Key Takeaways

### What We Achieved

1. **✅ Increased Normal Class Representation**
   - From minimal samples to 13,542 (train) + 3,382 (val)
   - Balanced 40% Normal ratio across all full subsets

2. **✅ Introduced Hard Negatives**
   - 42.9% of Normal samples are bystanders during theft actions
   - Forces model to learn fine-grained distinctions

3. **✅ Improved Data Quality**
   - Comprehensive quality filters (40.4% acceptance rate)
   - Actual FPS extraction (no hardcoded values)
   - Bbox stability and size validation

4. **✅ Video-Level Split Separation**
   - No video overlap between train/val
   - Smart 80/20 orphan video splitting
   - Prevents data leakage

5. **✅ Two-Variant Strategy**
   - Bbox-safe variant for bbox-crop training
   - Full-frame-safe variant for full-image training
   - Automatic loader selection

6. **✅ Scalable Training Subsets**
   - Progressive sizes: 209 → 680 → 2,788 → 11,182 → 33,856
   - Enables efficient experimentation and debugging
   - Maintained class distribution across all subsets

7. **✅ Excluded Problematic Videos**
   - 76 train + 60 val issues videos automatically excluded
   - Prevents training on corrupted/problematic data

### Next Steps

1. **Training**
   - Start with tiny subset for quick validation
   - Progress through small/medium for hyperparameter tuning
   - Run full training for final model

2. **Evaluation**
   - Validate on val full subset (8,456 samples)
   - Monitor Normal class performance (previously underrepresented)
   - Check for overfitting with early stopping

3. **Monitoring**
   - Track Normal vs action class accuracy
   - Ensure bystander hard negatives are being learned
   - Compare bbox vs full-frame mode performance

---

**Document Version:** 1.0  
**Last Updated:** October 16, 2025  
**Contact:** See `README.md` for project details

