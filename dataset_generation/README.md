# Dataset Generation Scripts

This folder contains all scripts and intermediate files used to generate the action classification dataset.

## 📁 Contents

### Scripts

1. **`build_normal_spans.py`**
   - Mines "Normal" (non-theft) samples from PKL track data
   - Extracts actual FPS from videos using cv2
   - Applies quality filters (bbox stability, size, frame coverage)
   - Generates hard negatives (bystanders during theft actions)
   - **Output**: `normal_spans_all.json` (38,985 Normal samples)

2. **`merge_dataset.py`**
   - Merges action samples with Normal samples
   - Assigns orphan videos to train/val (80/20 split)
   - Excludes problematic videos from issues files
   - Creates two dataset variants (bbox-safe, full-frame-safe)
   - **Output**: `filtered_samples_{split}_{variant}.json`

3. **`create_subsets.py`**
   - Generates stratified subsets (tiny, small, medium, large, full)
   - Applies 40% Normal ratio balancing
   - Creates subsets for both bbox and full-frame variants
   - Only creates 'full' subset for val split
   - **Output**: `../subsets/{variant}/filtered_samples_{split}_{subset}.json`

### Intermediate Files

- **`normal_spans_all.json`** (10.9 MB): All mined Normal samples
- **`normal_stats_all.json`**: Mining statistics
- **`normal_quality_all.txt`**: Quality metrics report
- **`filtered_samples_train_bbox.json`**: Train merged (bbox variant)
- **`filtered_samples_train_fullframe.json`**: Train merged (full-frame variant)
- **`filtered_samples_val_bbox.json`**: Val merged (bbox variant)
- **`filtered_samples_val_fullframe.json`**: Val merged (full-frame variant)
- **`dataset_variants_stats_train.json`**: Train merge statistics
- **`dataset_variants_stats_val.json`**: Val merge statistics
- **`build_normal_spans.log`**: Processing log from Normal mining
- **`training_subsets.json`** (OLD): Legacy subset management (no longer used)

## 🔄 Pipeline Execution Order

To regenerate the dataset from scratch:

```bash
# Step 1: Mine Normal samples from PKL tracks
python build_normal_spans.py --out_dir ./

# Step 2: Merge action + Normal samples
python merge_dataset.py \
  --splits train val \
  --orphan_train_ratio 0.80 \
  --in_dir ./ \
  --out_dir ./ \
  --issues_dir ../

# Step 3: Create subsets with 40% Normal ratio
python create_subsets.py \
  --splits train val \
  --normal_ratio 0.40 \
  --in_dir ./ \
  --out_dir ../
```

**Total Processing Time**: ~4 hours (mainly Step 1: Normal mining from 31,999 videos)

## 📊 Key Parameters

### Normal Mining (`build_normal_spans.py`)

| Parameter | Value | Purpose |
|-----------|-------|---------|
| MIN_SPAN_DURATION | 2.0 sec | Match action clip lengths |
| MAX_SPAN_DURATION | 6.0 sec | Avoid overly long samples |
| MIN_VALID_FRAMES | 80% | Require consistent tracking |
| BBOX_MIN_AREA | 2000 px² | Exclude tiny/occluded people |
| MAX_SPANS_PER_TRACK | 5 | Control quota |
| MAX_NORMAL_PER_VIDEO | 20 | Prevent over-representation |

### Merging (`merge_dataset.py`)

| Parameter | Value | Purpose |
|-----------|-------|---------|
| ORPHAN_TRAIN_RATIO | 0.80 | 80% train / 20% val split for orphans |
| ISSUES_EXCLUSION | Enabled | Exclude problematic videos |
| TWO_VARIANTS | Yes | Bbox-safe & full-frame-safe |

### Subset Creation (`create_subsets.py`)

| Subset | Max Videos | Target Samples | Actual (Bbox) | Actual (Full-Frame) |
|--------|------------|----------------|---------------|---------------------|
| Tiny | 150 | 250 | 209 | 221 |
| Small | 500 | 1,200 | 680 | 771 |
| Medium | 2,000 | 5,000 | 2,788 | 3,066 |
| Large | 8,000 | 15,000 | 11,182 | 12,447 |
| Full | All | All | 33,856 | 33,856 |

## 🎯 Output Structure

After running the pipeline, the final structure is:

```
action_classification/
├── dataset_generation/          # This folder
│   ├── *.py                     # Generation scripts
│   ├── normal_spans_all.json    # Intermediate: mined Normal samples
│   ├── filtered_samples_*.json  # Intermediate: merged datasets
│   └── *.log, *.txt             # Logs and reports
│
└── subsets/                     # Final datasets (used by dataloader)
    ├── bbox/
    │   ├── filtered_samples_train_tiny.json
    │   ├── filtered_samples_train_small.json
    │   ├── filtered_samples_train_medium.json
    │   ├── filtered_samples_train_large.json
    │   ├── filtered_samples_train_full.json
    │   ├── filtered_samples_val_full.json
    │   └── subset_stats_*.json
    │
    └── fullframe/
        └── [same structure as bbox]
```

## 🔍 Quality Metrics

**Normal Sample Acceptance Rate**: 40.4%
- Total candidates: 96,615 spans
- Accepted: 38,985 spans
- Filtered: 57,630 spans (quality issues)

**Source Diversity**:
- Empty Grounding: 41.4%
- Bystander During Action: 42.9% (hard negatives!)
- Bystander Before/After: 15.7%

**Video Coverage**:
- Videos Processed: 31,999
- Videos with Normal Samples: 24,630 (77%)
- Avg Spans per Video: 1.58

## ⚠️ Important Notes

1. **Don't Delete This Folder**: Contains scripts needed for future dataset regeneration
2. **Intermediate Files**: Can be regenerated but take ~4 hours
3. **PKL Files**: Not stored here, accessed from S3 during processing
4. **FPS Extraction**: Videos temporarily downloaded, FPS extracted, then deleted
5. **Reproducibility**: All random operations are seeded for reproducibility

## 📚 Documentation

For full details, see:
- **`../DATASET_STATISTICS.md`**: Comprehensive dataset statistics and pipeline documentation
- **`../dataset_plan.md`**: Original design plan and algorithms
- **`../README.md`**: Training and evaluation usage guide

## 🔧 Troubleshooting

**Issue**: Out of memory during Normal mining
- **Solution**: Process in batches (script already does this)

**Issue**: Mismatched FPS
- **Solution**: Script now extracts actual FPS per video (not hardcoded)

**Issue**: Missing PKL files
- **Solution**: Check S3 paths in `config.py`, ensure `.mp4` extension is stripped

**Issue**: Slow processing
- **Solution**: Normal - processes 4-5 videos/second, ~4 hours for 32k videos

---

**Generated**: October 16, 2025  
**Version**: 1.0



