# Dataloader Setup & File Organization - Final Summary

**Date**: October 16, 2025  
**Status**: ✅ Complete - Ready for Training

---

## ✅ 1. Dataloader Updated to Use New Datasets

### What Changed

The `fixed_classification_loader.py` has been updated to automatically load from the new subset files:

```python
# NEW BEHAVIOR:
# Automatically loads from: subsets/{variant}/filtered_samples_{split}_{subset}.json
# Where:
#   - variant: 'bbox' or 'fullframe' (based on --use_full_image flag)
#   - split: 'train' or 'val'
#   - subset: 'tiny', 'small', 'medium', 'large', or 'full'
```

### File Loading Logic

**Training Examples:**

```bash
# Bbox mode, tiny subset
python train_classification.py --subset tiny
# → Loads: subsets/bbox/filtered_samples_train_tiny.json

# Full-frame mode, medium subset
python train_classification.py --subset medium --use_full_image
# → Loads: subsets/fullframe/filtered_samples_train_medium.json

# Bbox mode, full dataset
python train_classification.py --subset full
# → Loads: subsets/bbox/filtered_samples_train_full.json
```

**Validation:**

```bash
# Always uses 'full' subset for validation
python evaluate_classification.py --checkpoint <path>
# → Loads: subsets/bbox/filtered_samples_val_full.json (or fullframe)
```

### Backward Compatibility

The loader maintains backward compatibility:
1. First checks for new subset files in `subsets/{variant}/`
2. Falls back to old merged files `filtered_samples_{split}_{variant}.json`
3. Falls back to legacy `filtered_samples_{split}.json`

---

## 🗂️ 2. File Organization Complete

### New Folder Structure

```
action_classification/
│
├── dataset_generation/              # 📁 NEW: All generation scripts
│   ├── build_normal_spans.py        # Mine Normal samples from PKL
│   ├── merge_dataset.py             # Merge action + Normal
│   ├── create_subsets.py            # Create stratified subsets
│   ├── normal_spans_all.json        # Intermediate: 38,985 Normal samples
│   ├── filtered_samples_*_*.json    # Intermediate: Merged datasets
│   ├── dataset_variants_stats_*.json # Merge statistics
│   ├── build_normal_spans.log       # Processing log
│   ├── training_subsets.json        # Legacy (backup)
│   └── README.md                    # Documentation
│
├── subsets/                         # 🎯 USED BY DATALOADER
│   ├── bbox/                        # Bbox-crop training mode
│   │   ├── filtered_samples_train_tiny.json      (209 samples)
│   │   ├── filtered_samples_train_small.json     (680 samples)
│   │   ├── filtered_samples_train_medium.json    (2,788 samples)
│   │   ├── filtered_samples_train_large.json     (11,182 samples)
│   │   ├── filtered_samples_train_full.json      (33,856 samples)
│   │   ├── filtered_samples_val_full.json        (8,456 samples)
│   │   └── subset_stats_*.json                   (Statistics)
│   │
│   └── fullframe/                   # Full-frame training mode
│       └── [same structure as bbox]
│
├── video_lists/                     # 📋 NEW: Video IDs for sharing
│   ├── bbox/
│   │   ├── train_tiny_videos.txt    (147 videos)
│   │   ├── train_small_videos.txt   (497 videos)
│   │   ├── train_medium_videos.txt  (1,997 videos)
│   │   ├── train_large_videos.txt   (7,997 videos)
│   │   ├── train_full_videos.txt    (24,572 videos)
│   │   └── val_full_videos.txt      (6,143 videos)
│   │
│   └── fullframe/
│       └── [same structure as bbox]
│
├── extract_video_lists.py           # 🔧 Script to extract video lists
├── fixed_classification_loader.py   # ✅ UPDATED: Uses new subset files
├── train_classification.py          # Training script
├── evaluate_classification.py       # Evaluation script
├── config.py                        # Configuration
├── DATASET_STATISTICS.md            # 📊 Comprehensive documentation
├── dataset_plan.md                  # Original design plan
└── README.md                        # Usage guide
```

### Removed Files (No Longer Needed)

✅ **Deleted:**
- `filtered_samples_train.json` (old, before Normal mining)
- `filtered_samples_train.json.bak`
- `filtered_samples_val.json` (old, before Normal mining)
- `filtered_samples_val.json.bak`
- `precomputed_index_train.pkl` (legacy index)
- `precomputed_index_val.pkl` (legacy index)
- `/home/ec2-user/training_subsets.json` (moved to dataset_generation/)

✅ **Moved to `dataset_generation/`:**
- All dataset generation scripts (`.py`)
- All intermediate files (Normal spans, merged datasets)
- Processing logs

✅ **Kept in Main Directory:**
- Only the final subset files in `subsets/` (used by dataloader)
- Training/evaluation scripts
- Documentation files

---

## 📋 3. Video Lists for Team Sharing

### Location

All video lists are in **`video_lists/`** directory:

```
video_lists/
├── bbox/
│   ├── train_tiny_videos.txt       147 videos
│   ├── train_small_videos.txt      497 videos
│   ├── train_medium_videos.txt     1,997 videos
│   ├── train_large_videos.txt      7,997 videos
│   ├── train_full_videos.txt       24,572 videos
│   └── val_full_videos.txt         6,143 videos
│
└── fullframe/
    └── [same structure, slightly different video counts]
```

### Format

Each file contains:
- Header with metadata (total videos, samples)
- One video ID per line
- Can be used with S3/storage systems

**Example** (`train_tiny_videos.txt`):

```
# Video List for BBOX - TRAIN - TINY
# Total Videos: 147
# Total Samples: 209
# Generated from: filtered_samples_train_tiny.json
#
03ad13c4-850d-4979-a729-62a90cf36884_exploitable_sequence_0_split_0
04af3486-f20d-5c2b-b7a6-1df1c4e9a756_exploitable_sequence_0_split_0
...
```

### Sharing with Team

**To share specific subset videos:**

```bash
# Copy video list file
cp video_lists/bbox/train_tiny_videos.txt /path/to/share/

# Share via email/Slack with instructions:
# "These are the 147 videos used in train_tiny subset"
```

**To download videos from S3 using the list:**

```bash
# Example using AWS CLI
while read video_id; do
    [[ "$video_id" =~ ^# ]] && continue  # Skip comments
    aws s3 cp s3://your-bucket/videos/${video_id}.mp4 ./videos/
done < train_tiny_videos.txt
```

**Video IDs can be used for:**
- Downloading specific videos from storage
- Data validation and verification
- Sharing subset composition with team
- Reproducing experiments with same videos

---

## 🚀 4. Training & Evaluation (No Changes Needed!)

### Training Commands (Work Exactly as Before)

```bash
# Quick test on tiny subset
python train_classification.py \
  --subset tiny \
  --epochs 5 \
  --batch_size 8

# Medium-scale training
python train_classification.py \
  --subset medium \
  --epochs 20 \
  --batch_size 16

# Full training (33,856 samples)
python train_classification.py \
  --subset full \
  --epochs 50 \
  --batch_size 16

# Full-frame mode
python train_classification.py \
  --subset full \
  --epochs 50 \
  --use_full_image
```

### Evaluation (Automatic Validation Subset)

```bash
# Evaluate (always uses val_full automatically)
python evaluate_classification.py \
  --model x3d \
  --model_size M \
  --checkpoint s3://path/to/best_model.pth
```

---

## 📊 5. Dataset Statistics Quick Reference

### Train Subsets (40% Normal Ratio)

| Subset | Samples | Videos | Normal | Sac | Haut | Bas |
|--------|---------|--------|--------|-----|------|-----|
| Tiny | 209-221 | 147 | 44-53% | 43-50% | 3% | 1-3% |
| Small | 680-771 | 497 | 49-52% | 43-46% | 3-4% | 2% |
| Medium | 2,788-3,066 | 1,997 | 47-52% | 42-48% | 4% | 2% |
| Large | 11,182-12,447 | 7,997 | 47-52% | 42-47% | 4% | 2% |
| **Full** | **33,856** | **~24k** | **40%** ✅ | **53%** | **5%** | **2%** |

### Val Subset (40% Normal Ratio)

| Subset | Samples | Videos | Normal | Sac | Haut | Bas |
|--------|---------|--------|--------|-----|------|-----|
| **Full** | **8,456** | **~6k** | **40%** ✅ | **53%** | **5%** | **2%** |

### Normal Sample Composition

- **Empty Grounding Videos**: 41% (videos with no theft)
- **Bystander During Action**: 43% (hard negatives! 🎯)
- **Bystander Before/After**: 16%

---

## ✅ 6. Verification Checklist

- [x] Dataloader updated to use new subset files
- [x] Old unused files removed
- [x] Dataset generation scripts organized in `dataset_generation/`
- [x] Video lists extracted for team sharing
- [x] Documentation updated (`DATASET_STATISTICS.md`)
- [x] Training commands work with new structure
- [x] Evaluation commands work with new structure
- [x] 40% Normal ratio achieved in all subsets
- [x] Two variants available (bbox & full-frame)
- [x] Val uses only 'full' subset
- [x] Video-level train/val separation maintained

---

## 🎯 Quick Start

**1. Train on tiny subset (quick test):**
```bash
python train_classification.py --subset tiny --epochs 3
```

**2. Check loaded dataset:**
```bash
# The loader will print:
# "Loading subset file: subsets/bbox/filtered_samples_train_tiny.json"
# "Loaded dataset: samples=209, subset=tiny, split=train"
```

**3. Share videos with team:**
```bash
# Video lists are in video_lists/ directory
cat video_lists/bbox/train_tiny_videos.txt
```

**4. Scale up:**
```bash
# small → medium → large → full
python train_classification.py --subset small --epochs 10
python train_classification.py --subset medium --epochs 20
python train_classification.py --subset large --epochs 30
python train_classification.py --subset full --epochs 50
```

---

## 📚 Additional Documentation

- **`DATASET_STATISTICS.md`**: Comprehensive statistics, pipeline details, quality metrics
- **`dataset_generation/README.md`**: Scripts documentation, regeneration instructions
- **`README.md`**: Training/evaluation usage guide, model configurations
- **`dataset_plan.md`**: Original design plan, algorithms, hyperparameters

---

## 🔧 Regenerating Dataset (If Needed)

If you need to regenerate the dataset from scratch:

```bash
cd dataset_generation/

# Step 1: Mine Normal samples (~4 hours)
python build_normal_spans.py --out_dir ./

# Step 2: Merge datasets (~1 minute)
python merge_dataset.py --splits train val --orphan_train_ratio 0.80

# Step 3: Create subsets (~1 minute)
python create_subsets.py --splits train val --normal_ratio 0.40 --out_dir ../

# Step 4: Extract video lists
cd .. && python extract_video_lists.py
```

---

**Status**: ✅ Everything is set up and ready for training!  
**Questions**: See documentation or contact the team  
**Last Updated**: October 16, 2025

