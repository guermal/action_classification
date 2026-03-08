# Action Classification Dataset Improvement Plan

## Current Dataset Pipeline (Baseline)

### Data Sources
- **Grounding files**: Track IDs and timespans for theft actions
- **PKL files** (people_masks): Per-frame bboxes with track IDs
- **train.json**: Action class annotations with timespans per video
- **Videos**: Variable FPS, downloaded from S3

### Current Logic
1. Read grounding file for each video
   - If **non-empty** → video contains theft actions
   - Extract `(track_id, timespan)` pairs from grounding
2. Use track_id to extract bboxes from PKL files
   - Frame indices computed from timespan using video FPS (from cv2)
   - Access PKL keys with frame indices, then use track_id to get bboxes
   - Skip sample if no frames contain the track_id (mismatch between grounding and PKL)
3. Match timespan to action class in train.json
4. For **Normal** class (empty grounding):
   - Select arbitrary timespan from video
   - Use **full-frame** sampling (no bbox crop)
5. Output: `filtered_samples_{split}.json` with `[video, track_id, start_s, end_s, action_class]`

### Current Issues
- **Normal overfitting**: Full-frame Normal vs bbox-cropped actions → distribution mismatch
- **FPS inconsistency**: Fixed frame count → variable temporal coverage (e.g., 16 frames = 0.5s @ 30fps, 1.0s @ 15fps)
- **Limited Normal diversity**: Only videos with empty grounding, no person-level Normal samples
- **Missed Normal sources**: Non-grounded tracks in action videos unused

---

## Proposed Improvements

### **Phase 1: Normal Sample Mining from PKL Tracks**

#### Goal
Generate diverse Normal samples using **person crops** (bbox-based) to match action sample distribution.

#### 1.1 Track Span Builder (`build_normal_spans.py`)

**Normal Sources:**
1. **Empty-grounding videos**: Extract all track spans from PKL
2. **Action videos with multiple tracks**: Non-grounded track_ids in action videos
3. **Temporal gaps in action videos**: Time windows without annotated actions

**Algorithm:**
```
For each video in split:
  1. Load PKL → extract all track_ids and frame ranges
  2. Load grounding + train.json annotations
  
  For each track_id in PKL:
    a. Group frames into continuous spans (gap_threshold ≤ 2 sec)
    b. Filter by duration: min=1.5s, max=10s
    c. Compute IoU over time with ALL annotated action timespans
    d. Exclude span if:
       - IoU > 0 with any action timespan
       - Within temporal_margin (0.5-1.0s) of action boundaries
       - Track_id appears in grounding for that video
    
    e. Quality filters:
       - Min valid frames: ≥ 8 frames
       - Bbox stability: reject if >30% frames have erratic jumps (>50% size change)
       - Bbox size: reject if median area < 1000 px² (too small/distant)
       - Frame coverage: ≥70% of span must have bbox present
    
    f. Quota management (prevent video bias):
       - Sample max 3 spans per track_id (start/middle/end)
       - Cap at 5 Normal spans per video
       - Stratify by span duration (short/medium/long)
```

**Outputs:**
- `normal_spans_{split}.json`: `[video, track_id, start_s, end_s, 'Normal']`
- `normal_stats_{split}.json`: Distribution metrics (per-video counts, duration histogram)
- `normal_quality_{split}.txt`: Quality check logs (filtered spans, reasons)

**Key Improvements:**
- **Multi-source Normal**: Includes tracks from action videos (not just empty-grounding)
- **Hard negatives**: Prioritize tracks 2-5s before/after actions as harder examples
- **Bbox-based consistency**: All Normal samples use crops, matching action distribution
- **Temporal diversity**: Spans cover full video timeline (start/middle/end)

---

#### 1.2 Dataset Merger (`merge_dataset.py`)

Combine action + Normal samples with class balancing.

**Logic:**
```python
1. Load action samples (filtered_samples_{split}.json)
2. Load Normal spans (normal_spans_{split}.json)
3. Compute class distribution
4. Target Normal ratio: 30-40% of total dataset
5. Undersample Normal if needed (stratified by video for diversity)
6. Merge → shuffle → save as filtered_samples_{split}_v2.json
```

**Config Parameters:**
- `NORMAL_RATIO`: 0.35 (target fraction of dataset)
- `MAX_NORMAL_PER_VIDEO`: 5
- `BALANCE_STRATEGY`: 'undersample' | 'weighted_sampler'
- `MIN_NORMAL_COUNT`: Ensure minimum Normal samples per split

**Outputs:**
- `filtered_samples_{split}_v2.json`: Merged dataset
- `class_distribution_{split}.json`: Per-class counts and ratios

---

#### 1.3 Full-Frame Mode: Two-Variant Strategy

**Problem Identified:**

When training with **full-frame mode** (`USE_FULL_IMAGE=True`), bystander Normal samples that temporally overlap with actions create **label ambiguity**:

```
Example: Video frame at t=10s during a theft action
├─ Track 1 (bbox x=100-150): Person stealing → Action class
└─ Track 2 (bbox x=300-400): Bystander → Normal class

Bbox mode:  Crops Track 2 → sees only bystander → ✅ Clean Normal label
Full-frame: Shows entire frame → sees BOTH people → ❌ Confusing supervision
```

The model sees theft happening in the frame but is labeled "Normal" → **conflicting gradients**.

---

##### Solution: Generate Two Dataset Variants

**Variant 1: Bbox-Safe** (`filtered_samples_{split}_bbox.json`)
- **Includes ALL Normal sources:**
  - ✅ Bystanders during actions (hard negatives)
  - ✅ Bystanders before/after actions
  - ✅ Empty-grounding videos
- **Use when:** `USE_FULL_IMAGE=False` (bbox crops isolate individuals)

**Variant 2: Full-Frame-Safe** (`filtered_samples_{split}_fullframe.json`)
- **Excludes temporally overlapping Normal:**
  - ❌ NO bystanders during actions (would show action in full frame)
  - ✅ Bystanders before/after actions (if gap ≥ safety margin)
  - ✅ Empty-grounding videos (no actions at all)
- **Use when:** `USE_FULL_IMAGE=True` (full frames need clean temporal separation)

---

##### Implementation Details

**Step 1: Update `build_normal_spans.py` - Add Overlap Detection**

```python
def categorize_span_with_safety(span, action_timespans, full_frame_margin=2.0):
    """
    Categorize Normal span and check if full-frame safe.
    
    Args:
        span: Dict with 'start' and 'end' timestamps
        action_timespans: List of action timespans in same video
        full_frame_margin: Min seconds gap for full-frame safety
    
    Returns:
        (span_type: str, is_full_frame_safe: bool)
    """
    span_start, span_end = span['start'], span['end']
    
    for action in action_timespans:
        action_start, action_end = action['start'], action['end']
        
        # Check temporal overlap
        overlap = max(0, min(span_end, action_end) - max(span_start, action_start))
        
        if overlap > 0:
            # Bystander during action → NOT safe for full-frame
            return ('bystander_during_action', False)
        
        # Check proximity (before action)
        if span_end < action_start:
            gap = action_start - span_end
            if gap <= BYSTANDER_BEFORE_WINDOW:
                # Safe only if gap >= safety margin
                is_safe = (gap >= full_frame_margin)
                return ('bystander_before_action', is_safe)
        
        # Check proximity (after action)
        if span_start > action_end:
            gap = span_start - action_end
            if gap <= BYSTANDER_AFTER_WINDOW:
                is_safe = (gap >= full_frame_margin)
                return ('bystander_after_action', is_safe)
    
    # No actions in video → always safe
    return ('empty_grounding_video', True)


# In main loop, add flag to each Normal span:
for span in candidate_spans:
    span_type, is_full_frame_safe = categorize_span_with_safety(
        span, 
        action_timespans,
        full_frame_margin=FULL_FRAME_SAFETY_MARGIN
    )
    
    normal_span = {
        'video': video_id,
        'track_id': track_id,
        'start': span['start'],
        'end': span['end'],
        'class': 'Normal',
        'type': span_type,
        'priority': NORMAL_SOURCE_PRIORITIES[span_type],
        'full_frame_safe': is_full_frame_safe  # NEW FLAG
    }
    normal_spans.append(normal_span)
```

**Step 2: Update `merge_dataset.py` - Generate Two Outputs**

```python
def merge_and_create_variants(split, normal_spans_file, action_samples_file, normal_ratio=0.40):
    """
    Merge actions + Normal and create two dataset variants.
    
    Outputs:
        - filtered_samples_{split}_bbox.json: All Normal samples
        - filtered_samples_{split}_fullframe.json: Only full-frame-safe Normal
    """
    # Load data
    normal_spans = load_json(normal_spans_file)
    action_samples = load_json(action_samples_file)
    
    # === Variant 1: Bbox-Safe (all Normal samples) ===
    bbox_normal = normal_spans  # All Normal samples
    bbox_dataset = action_samples + bbox_normal
    
    # Balance to target ratio
    bbox_dataset = balance_dataset(bbox_dataset, normal_ratio, strategy='undersample')
    
    # Save
    save_json(f'filtered_samples_{split}_bbox.json', bbox_dataset)
    
    # === Variant 2: Full-Frame-Safe (filtered Normal) ===
    fullframe_normal = [
        s for s in normal_spans 
        if s.get('full_frame_safe', False)
    ]
    fullframe_dataset = action_samples + fullframe_normal
    
    # Balance (may have lower Normal ratio due to filtering)
    fullframe_dataset = balance_dataset(fullframe_dataset, normal_ratio, strategy='undersample')
    
    # Save
    save_json(f'filtered_samples_{split}_fullframe.json', fullframe_dataset)
    
    # === Statistics ===
    stats = {
        'bbox_variant': {
            'total': len(bbox_dataset),
            'actions': len(action_samples),
            'normal': len([s for s in bbox_dataset if s[4] == 'Normal']),
            'normal_breakdown': {
                'bystander_during': len([s for s in bbox_normal if s.get('type') == 'bystander_during_action']),
                'bystander_adjacent': len([s for s in bbox_normal if s.get('type') in ['bystander_before_action', 'bystander_after_action']]),
                'empty_grounding': len([s for s in bbox_normal if s.get('type') == 'empty_grounding_video'])
            }
        },
        'fullframe_variant': {
            'total': len(fullframe_dataset),
            'actions': len(action_samples),
            'normal': len([s for s in fullframe_dataset if s[4] == 'Normal']),
            'excluded_overlapping': len(bbox_normal) - len(fullframe_normal)
        }
    }
    
    save_json(f'dataset_variants_stats_{split}.json', stats)
    
    # Print summary
    print(f"\n=== Dataset Variants for {split} ===")
    print(f"Bbox-safe variant: {stats['bbox_variant']['total']} samples")
    print(f"  Actions: {stats['bbox_variant']['actions']}")
    print(f"  Normal: {stats['bbox_variant']['normal']}")
    print(f"    - During actions: {stats['bbox_variant']['normal_breakdown']['bystander_during']}")
    print(f"    - Adjacent: {stats['bbox_variant']['normal_breakdown']['bystander_adjacent']}")
    print(f"    - Empty videos: {stats['bbox_variant']['normal_breakdown']['empty_grounding']}")
    print(f"\nFull-frame-safe variant: {stats['fullframe_variant']['total']} samples")
    print(f"  Actions: {stats['fullframe_variant']['actions']}")
    print(f"  Normal: {stats['fullframe_variant']['normal']}")
    print(f"  Excluded overlapping: {stats['fullframe_variant']['excluded_overlapping']}")
    
    return stats
```

**Step 3: Update Loader - Auto-Select Dataset Variant**

**Location:** `FixedActionClassificationLoader._precomputed_paths()` (around line 205)

**Replace current implementation:**
```python
def _precomputed_paths(self, split: str) -> Tuple[Path, Path]:
    """Get paths to precomputed files based on use_full_image mode."""
    
    # Choose dataset variant based on training mode
    if self.use_full_image:
        # Full-frame mode: use temporally-clean dataset (no overlapping Normal)
        suffix = '_fullframe'
        logger.info(f"Full-frame mode: loading {suffix} variant (excludes overlapping Normal)")
    else:
        # Bbox mode: use all samples including hard negatives
        suffix = '_bbox'
        logger.info(f"Bbox mode: loading {suffix} variant (includes all Normal samples)")
    
    idx = self.base_dir / f"precomputed_index_{split}.pkl"
    flt = self.base_dir / f"filtered_samples_{split}{suffix}.json"
    
    # Fallback to original if variant doesn't exist (backward compatibility)
    if not flt.exists():
        logger.warning(f"Dataset variant {suffix} not found, falling back to filtered_samples_{split}.json")
        flt = self.base_dir / f"filtered_samples_{split}.json"
    
    return idx, flt
```

**Why:** Automatically loads the appropriate dataset based on training mode. No manual file switching needed.

---

##### Configuration Parameters

Add to `config_dataset.py`:

```python
# ============ Full-Frame Safety ============
FULL_FRAME_SAFETY_MARGIN = 2.0  # Minimum seconds between Normal and action
                                # for full-frame safety
                                # Range: 1.5-3.0
                                # Higher = safer labels, fewer Normal samples
                                # Lower = more Normal, risk of overlap

# Auto-selection behavior:
# - USE_FULL_IMAGE=False → loads filtered_samples_{split}_bbox.json
# - USE_FULL_IMAGE=True  → loads filtered_samples_{split}_fullframe.json
```

---

##### Expected Dataset Sizes

**Example: 1000 action samples, Normal mining generates:**
- 400 bystanders during actions
- 200 bystanders before/after (with 2s margin)
- 300 from empty-grounding videos

| Dataset Variant | Actions | Normal Total | Normal Breakdown | Total | Normal % |
|----------------|---------|--------------|------------------|-------|----------|
| **Bbox-safe** | 1000 | ~700 | 400 during + 200 adjacent + 300 empty | ~1700 | 41% |
| **Full-frame-safe** | 1000 | ~500 | 0 during + 200 adjacent + 300 empty | ~1500 | 33% |

**Trade-off:**
- Bbox mode: Gets ~200 hard negatives (bystanders during action) → better discrimination
- Full-frame mode: Loses hard negatives but gains clean labels → more stable training

---

##### Usage Examples

**Training with Bboxes** (maximum hard negatives):
```bash
python train_classification.py --model x3d --epochs 50
# Automatically loads: filtered_samples_train_bbox.json
# Includes bystanders during actions (safe via bbox cropping)
```

**Training Full-Frame** (clean temporal separation):
```bash
python train_classification.py --model x3d --epochs 50 --use_full_image
# Automatically loads: filtered_samples_train_fullframe.json
# Excludes temporally overlapping Normal
```

**Evaluation** (must match training mode):
```bash
# If trained with bboxes
python evaluate_classification.py --model x3d --checkpoint best.pth

# If trained full-frame
python evaluate_classification.py --model x3d --checkpoint best.pth --use_full_image
```

---

##### Benefits

| Aspect | Benefit |
|--------|---------|
| **Label Quality** | No conflicting supervision in full-frame mode |
| **Flexibility** | Switch between bbox/full-frame without regenerating data |
| **Transparency** | Explicit about what's included/excluded per variant |
| **Hard Negatives** | Bbox mode gets challenging bystanders, full-frame gets cleaner signal |
| **Debugging** | Easy to compare bbox vs full-frame with matched action samples |
| **Backward Compatible** | Falls back to original files if variants not found |

---

##### Validation Checklist

Before using variants in production:

- [ ] Verify `full_frame_safe` flag computed correctly in `build_normal_spans.py`
- [ ] Check both variants generated with expected sample counts
- [ ] Validate no temporal overlap in full-frame variant (spot check 20-50 samples)
- [ ] Confirm loader auto-selects correct variant based on `USE_FULL_IMAGE`
- [ ] Test switching modes: train with bboxes, eval with full-frame (and vice versa)
- [ ] Compare class distribution between variants (should be similar)

---

##### Tuning Full-Frame Safety Margin

**If full-frame variant has too few Normal samples:**
```python
FULL_FRAME_SAFETY_MARGIN = 1.5  # Decrease margin
# Allows bystanders closer to action (1.5s gap)
# More Normal samples, slight risk of visual overlap
```

**If full-frame validation shows confusion near action boundaries:**
```python
FULL_FRAME_SAFETY_MARGIN = 3.0  # Increase margin
# Stricter temporal separation (3s gap)
# Fewer Normal samples, cleaner labels
```

**Recommended:** Start with 2.0s, adjust based on validation metrics.

---

### **Phase 2: FPS Normalization with Bbox Interpolation**

#### Goal
Sample frames at **fixed temporal rate** (target_fps) to ensure consistent motion dynamics across variable-FPS videos.

#### 2.1 Temporal Resampling (integrate into loader)

**Current Problem:**
- Fixed `work_memory_length=16` frames from any video
- 16 frames @ 30fps = 0.53s, @ 15fps = 1.07s → inconsistent temporal coverage
- Motion dynamics not comparable across videos

**Solution: Time-based sampling**

**Key changes in `get_cropped_frames()`:**
```python
TARGET_FPS = 12  # or 8/10/15, tune for temporal detail vs compute

# Compute target timestamps at fixed temporal rate
duration = action_end - action_start
n_target_frames = min(work_memory_length, int(duration * TARGET_FPS) + 1)
target_timestamps = np.linspace(action_start, action_end, n_target_frames)

# Map timestamps → frame indices (using video's actual FPS)
video_fps = cap.get(cv2.CAP_PROP_FPS)
target_frame_indices = [int(t * video_fps) for t in target_timestamps]

# For bboxes: interpolate coordinates between PKL entries
interpolated_bboxes = [interpolate_bbox(pkl_data, track_id, frame_idx, video_fps) 
                       for frame_idx in target_frame_indices]
```

#### 2.2 Bbox Interpolation Function

**Linear interpolation between nearest PKL frames:**
```python
def interpolate_bbox(pkl_data, track_id, target_frame, video_fps, max_gap=15):
    """
    Linearly interpolate bbox at target_frame using nearest neighbors in PKL.
    
    Args:
        pkl_data: Dict[frame_id -> {track_id -> (bbox, conf, class)}]
        track_id: Target track ID
        target_frame: Frame index to interpolate at
        video_fps: Video FPS for gap threshold
        max_gap: Max frames between bracketing frames (default 15 = ~0.5s @ 30fps)
    
    Returns:
        bbox: [x1, y1, x2, y2] or None if gap too large
    """
    frames_with_track = sorted([f for f in pkl_data if track_id in pkl_data[f]])
    
    # Exact match
    if target_frame in frames_with_track:
        return pkl_data[target_frame][track_id][0]
    
    # Find bracketing frames
    lower = [f for f in frames_with_track if f <= target_frame]
    upper = [f for f in frames_with_track if f > target_frame]
    
    if not lower or not upper:
        # Out of range or gap too large → nearest neighbor
        nearest = min(frames_with_track, key=lambda f: abs(f - target_frame))
        if abs(nearest - target_frame) > max_gap:
            return None  # skip this frame
        return pkl_data[nearest][track_id][0]
    
    f1, f2 = lower[-1], upper[0]
    
    # Check gap size
    if (f2 - f1) > max_gap:
        # Use nearest neighbor instead
        nearest = f1 if (target_frame - f1) < (f2 - target_frame) else f2
        return pkl_data[nearest][track_id][0]
    
    # Linear interpolation
    bbox1 = np.array(pkl_data[f1][track_id][0])
    bbox2 = np.array(pkl_data[f2][track_id][0])
    alpha = (target_frame - f1) / (f2 - f1)
    bbox_interp = bbox1 * (1 - alpha) + bbox2 * alpha
    
    return bbox_interp.astype(int)
```

**Edge Cases:**
- **Short actions (<1s)**: Duplicate frames to reach `work_memory_length`
- **Large gaps in PKL**: Skip frames beyond `max_gap` threshold
- **Track discontinuity**: Split into sub-spans, process each independently
- **Low FPS videos**: Allow frame duplication when `n_target_frames < work_memory_length`

**Benefits:**
- Consistent temporal coverage: every sample spans ~same real duration
- Motion dynamics comparable across videos
- No video re-encoding needed (on-the-fly sampling)
- Maintains spatial resolution (no downsampling)

---

#### 2.3 Precompute Temporal Index (`build_temporal_index.py`)

Extend existing `precomputed_index_{split}.pkl` with interpolation metadata.

**Additional fields per sample:**
```python
{
  'video|track|start|end': {
    'valid_frames': [list of original PKL frame indices],
    'fps': float,
    'continuous_segments': [  # track spans without large gaps
      {'start_frame': int, 'end_frame': int, 'frame_count': int},
      ...
    ],
    'interpolation_safe': bool,  # True if all gaps < max_gap
    'max_gap_frames': int,  # largest gap in this span
    'bbox_stability_score': float,  # 0-1, based on size variance
  }
}
```

**Use case:** Loader checks `interpolation_safe` flag; if False, falls back to original nearest-neighbor sampling.

---

#### 2.4 Loader Integration Guide (`fixed_classification_loader.py`)

This section details exact changes needed to integrate FPS normalization and bbox interpolation into the existing loader.

**Target File:** `action_classification/fixed_classification_loader.py`

---

##### **Step 1: Add Config Access**

**Location:** `FixedActionClassificationLoader.__init__()` (around line 131-170)

**Add after line 167** (after `self.use_full_image` assignment):
```python
# Phase 2 config (FPS normalization)
self.use_temporal_normalization = getattr(ClassificationConfig, 'USE_TEMPORAL_NORMALIZATION', False)
self.target_fps = getattr(ClassificationConfig, 'TARGET_FPS', 12)
self.enable_bbox_interpolation = getattr(ClassificationConfig, 'ENABLE_BBOX_INTERPOLATION', True)
self.max_bbox_gap_frames = getattr(ClassificationConfig, 'MAX_BBOX_GAP_FRAMES', 15)
self.interpolation_method = getattr(ClassificationConfig, 'INTERPOLATION_METHOD', 'linear')
self.smooth_after_interpolation = getattr(ClassificationConfig, 'SMOOTH_AFTER_INTERPOLATION', True)
self.smoothing_alpha = getattr(ClassificationConfig, 'SMOOTHING_ALPHA', 0.15)
```

**Why:** Makes Phase 2 config accessible to loader methods. Uses `getattr` with defaults for backward compatibility.

---

##### **Step 2: Add Bbox Interpolation Method**

**Location:** Add new method after `segment_sampler()` (around line 385)

**Insert new method:**
```python
def _interpolate_bbox(self, pkl_data: dict, track_id: int, target_frame: int, video_fps: float) -> Optional[np.ndarray]:
    """
    Linearly interpolate bbox at target_frame using nearest PKL entries.
    
    Args:
        pkl_data: Dict[frame_id -> {track_id -> (bbox, conf, class)}]
        track_id: Target track ID
        target_frame: Frame index to interpolate at
        video_fps: Video FPS (for logging)
    
    Returns:
        bbox as [x1, y1, x2, y2] or None if gap too large
    """
    max_gap = self.max_bbox_gap_frames
    
    # Get frames where track exists
    frames_with_track = sorted([f for f in pkl_data if track_id in pkl_data[f]])
    
    if not frames_with_track:
        return None
    
    # Exact match
    if target_frame in frames_with_track:
        bbox, _, _ = pkl_data[target_frame][track_id]
        return np.array(bbox)
    
    # Find bracketing frames
    lower = [f for f in frames_with_track if f <= target_frame]
    upper = [f for f in frames_with_track if f > target_frame]
    
    # Out of range → nearest neighbor fallback
    if not lower or not upper:
        nearest = min(frames_with_track, key=lambda f: abs(f - target_frame))
        gap = abs(nearest - target_frame)
        if gap > max_gap:
            logger.debug(f"Frame {target_frame} too far from nearest ({gap} > {max_gap})")
            return None
        bbox, _, _ = pkl_data[nearest][track_id]
        return np.array(bbox)
    
    f1, f2 = lower[-1], upper[0]
    gap = f2 - f1
    
    # Gap too large → nearest neighbor
    if gap > max_gap:
        nearest = f1 if (target_frame - f1) < (f2 - target_frame) else f2
        bbox, _, _ = pkl_data[nearest][track_id]
        logger.debug(f"Gap {gap} > {max_gap}, using nearest frame {nearest}")
        return np.array(bbox)
    
    # Linear interpolation
    if self.interpolation_method == 'linear':
        bbox1 = np.array(pkl_data[f1][track_id][0])
        bbox2 = np.array(pkl_data[f2][track_id][0])
        alpha = (target_frame - f1) / (f2 - f1)
        bbox_interp = bbox1 * (1 - alpha) + bbox2 * alpha
        return bbox_interp.astype(int)
    else:  # nearest
        nearest = f1 if (target_frame - f1) < (f2 - target_frame) else f2
        bbox, _, _ = pkl_data[nearest][track_id]
        return np.array(bbox)
```

**Why:** Implements bbox interpolation algorithm from dataset_plan.md. Handles edge cases (gaps, out of range).

---

##### **Step 3: Add Bbox Smoothing Helper (Optional)**

**Location:** Add after `_interpolate_bbox()` (optional enhancement)

```python
def _smooth_interpolated_bboxes(self, bboxes: List[np.ndarray]) -> List[np.ndarray]:
    """
    Apply exponential smoothing to interpolated bboxes.
    
    Args:
        bboxes: List of bbox arrays [x1, y1, x2, y2]
    
    Returns:
        Smoothed bboxes
    """
    if not bboxes or not self.smooth_after_interpolation:
        return bboxes
    
    alpha = self.smoothing_alpha
    smoothed = [bboxes[0]]  # First bbox unchanged
    
    for i in range(1, len(bboxes)):
        # Exponential smoothing
        smoothed_bbox = alpha * bboxes[i] + (1 - alpha) * smoothed[-1]
        smoothed.append(smoothed_bbox.astype(int))
    
    return smoothed
```

**Why:** Reduces jitter from linear interpolation. Optional but recommended.

---

##### **Step 4: Modify `get_cropped_frames()` - Temporal Normalization**

**Location:** `get_cropped_frames()` method, around line 386-492

**Find this section** (around line 494-545):
```python
# Get PKL data
s3 = boto3.client('s3')
pkl_key = os.path.join(prefix_results, filename + '.pkl')
response = s3.get_object(Bucket=source_bucket, Key=pkl_key)
pkl_data = pickle.loads(response['Body'].read())

# Prefer precomputed valid frames if available
work_indices = None
if self.precomputed_index is not None:
    key = f"{filename}|{int(track_id)}|{float(action_start):.{self.precision_decimals}f}|{float(action_end):.{self.precision_decimals}f}"
    if key in self.precomputed_index:
        valid_frames = self.precomputed_index[key].get('valid_frames', [])
        if len(valid_frames) >= self.work_memory_length:
            positions = np.linspace(0, len(valid_frames) - 1, self.work_memory_length).astype(np.int32)
            work_indices = np.array([valid_frames[pos] for pos in positions], dtype=np.int32)
        else:
            work_indices = np.array(valid_frames, dtype=np.int32)
        logger.debug(f"work_indices (from precomputed)={work_indices}")
```

**Replace with:**
```python
# Get PKL data
s3 = boto3.client('s3')
pkl_key = os.path.join(prefix_results, filename + '.pkl')
response = s3.get_object(Bucket=source_bucket, Key=pkl_key)
pkl_data = pickle.loads(response['Body'].read())

# === NEW: Temporal normalization (Phase 2) ===
work_indices = None
work_bboxes = None  # Pre-computed interpolated bboxes
use_interpolation = False

if self.use_temporal_normalization:
    # Compute target timestamps at fixed TARGET_FPS
    duration = action_end - action_start
    n_target_frames = min(self.work_memory_length, int(duration * self.target_fps) + 1)
    
    # Handle very short actions
    if n_target_frames < 1:
        n_target_frames = min(1, self.work_memory_length)
    
    # Generate target timestamps
    target_timestamps = np.linspace(action_start, action_end, n_target_frames)
    
    # Map timestamps to frame indices using video FPS
    work_indices = np.array([int(t * fps) for t in target_timestamps], dtype=np.int32)
    
    # Pre-interpolate bboxes if enabled
    if self.enable_bbox_interpolation:
        use_interpolation = True
        work_bboxes = []
        for frame_idx in work_indices:
            bbox = self._interpolate_bbox(pkl_data, track_id, int(frame_idx), fps)
            work_bboxes.append(bbox)
        
        # Optional: smooth interpolated bboxes
        if self.smooth_after_interpolation:
            valid_bboxes = [b for b in work_bboxes if b is not None]
            if valid_bboxes:
                smoothed = self._smooth_interpolated_bboxes(valid_bboxes)
                # Map back to original indices (preserving None entries)
                smooth_idx = 0
                for i in range(len(work_bboxes)):
                    if work_bboxes[i] is not None:
                        work_bboxes[i] = smoothed[smooth_idx]
                        smooth_idx += 1
        
        logger.debug(f"Interpolated {len([b for b in work_bboxes if b is not None])}/{len(work_bboxes)} bboxes")
    
    logger.debug(f"Temporal normalization: {n_target_frames} frames @ {self.target_fps} fps")

# === Original logic (Phase 1 or fallback) ===
elif self.precomputed_index is not None:
    key = f"{filename}|{int(track_id)}|{float(action_start):.{self.precision_decimals}f}|{float(action_end):.{self.precision_decimals}f}"
    if key in self.precomputed_index:
        valid_frames = self.precomputed_index[key].get('valid_frames', [])
        if len(valid_frames) >= self.work_memory_length:
            positions = np.linspace(0, len(valid_frames) - 1, self.work_memory_length).astype(np.int32)
            work_indices = np.array([valid_frames[pos] for pos in positions], dtype=np.int32)
        else:
            work_indices = np.array(valid_frames, dtype=np.int32)
        logger.debug(f"work_indices (from precomputed)={work_indices}")
```

**Why:** Implements temporal normalization at fixed TARGET_FPS. Pre-computes interpolated bboxes for efficiency.

---

##### **Step 5: Modify Frame Reading Loop - Use Interpolated Bboxes**

**Location:** Frame reading loop (around line 550-604)

**Find this section:**
```python
for target_idx in sorted_indices:
    # Advance sequentially to the target frame
    while current_pos < target_idx:
        cap.grab()
        current_pos += 1
    ret, frame = cap.read()
    current_pos += 1
    if not ret:
        logger.debug(f"Failed to read frame {target_idx}")
        continue
    # PKL presence checks
    if target_idx not in pkl_data:
        logger.debug(f"Frame {target_idx} not found in PKL data")
        continue
    if track_id not in pkl_data[target_idx]:
        logger.debug(f"Track {track_id} not found in frame {target_idx}")
        continue
    # Get bbox (smoothed preferred)
    if target_idx in smoothed_boxes:
        bbox = smoothed_boxes[target_idx]
        logger.debug(f"Using smoothed bbox for frame {target_idx}")
    else:
        bbox, confidence, class_id = pkl_data[target_idx][track_id]
        bbox = np.array(bbox)
        logger.debug(f"Using original bbox for frame {target_idx}")
```

**Replace with:**
```python
for idx, target_idx in enumerate(sorted_indices):
    # Advance sequentially to the target frame
    while current_pos < target_idx:
        cap.grab()
        current_pos += 1
    ret, frame = cap.read()
    current_pos += 1
    if not ret:
        logger.debug(f"Failed to read frame {target_idx}")
        continue
    
    # === NEW: Get bbox (interpolated or original) ===
    bbox = None
    
    if use_interpolation and work_bboxes is not None:
        # Use pre-interpolated bbox
        bbox = work_bboxes[idx]
        if bbox is None:
            logger.debug(f"Interpolation failed for frame {target_idx}, skipping")
            continue
        logger.debug(f"Using interpolated bbox for frame {target_idx}")
    else:
        # Original logic: PKL lookup with smoothing
        if target_idx not in pkl_data:
            logger.debug(f"Frame {target_idx} not found in PKL data")
            continue
        if track_id not in pkl_data[target_idx]:
            logger.debug(f"Track {track_id} not found in frame {target_idx}")
            continue
        
        # Get bbox (smoothed preferred)
        if target_idx in smoothed_boxes:
            bbox = smoothed_boxes[target_idx]
            logger.debug(f"Using smoothed bbox for frame {target_idx}")
        else:
            bbox, confidence, class_id = pkl_data[target_idx][track_id]
            bbox = np.array(bbox)
            logger.debug(f"Using original bbox for frame {target_idx}")
```

**Why:** Uses interpolated bboxes when available, falls back to original PKL lookup. Maintains backward compatibility.

---

##### **Step 6: Update Config File**

**Location:** `action_classification/config.py` (around line 368-385)

**Add after existing config (around line 385):**
```python
# ========== Phase 2: FPS Normalization ==========
# Temporal sampling
USE_TEMPORAL_NORMALIZATION = False  # Enable after Phase 2 implementation
TARGET_FPS = 12                     # Fixed sampling rate (8/10/12/15)
ALLOW_FRAME_DUPLICATION = True      # For short spans/low-FPS videos
MIN_FRAMES_FOR_DUPLICATION = 4

# Bbox interpolation
ENABLE_BBOX_INTERPOLATION = True
MAX_BBOX_GAP_FRAMES = 15            # Max gap for interpolation (~0.5s @ 30fps)
INTERPOLATION_METHOD = 'linear'     # 'linear' | 'nearest'
SMOOTH_AFTER_INTERPOLATION = True
SMOOTHING_ALPHA = 0.15              # Lower = more smoothing (0.1-0.3)
```

**Why:** Makes Phase 2 config available. Start with `USE_TEMPORAL_NORMALIZATION=False` for safety, enable after testing.

---

##### **Integration Checklist**

Before enabling Phase 2 in production:

- [ ] **Step 1**: Add config access to `__init__()`
- [ ] **Step 2**: Add `_interpolate_bbox()` method
- [ ] **Step 3**: Add `_smooth_interpolated_bboxes()` (optional)
- [ ] **Step 4**: Modify `get_cropped_frames()` for temporal normalization
- [ ] **Step 5**: Update frame reading loop to use interpolated bboxes
- [ ] **Step 6**: Add Phase 2 config to `config.py`
- [ ] **Test 1**: Run with `USE_TEMPORAL_NORMALIZATION=False` (Phase 1 only)
- [ ] **Test 2**: Enable `USE_TEMPORAL_NORMALIZATION=True` on tiny subset
- [ ] **Test 3**: Validate bbox quality visually (sample 20-50 clips)
- [ ] **Test 4**: Compare metrics: Phase 1 only vs Phase 1+2

---

##### **Backward Compatibility Notes**

1. **Phase 1 Only**: Set `USE_TEMPORAL_NORMALIZATION=False` → loader works as before
2. **Phase 1 + 2**: Set `USE_TEMPORAL_NORMALIZATION=True` → uses new FPS normalization
3. **Config defaults**: Use `getattr()` with defaults → safe if config keys missing
4. **Precomputed index**: Still used when temporal normalization disabled

---

##### **Testing Strategy**

**Test 1: Verify Interpolation Quality**
```python
# After Step 2, test interpolation function directly
loader = FixedActionClassificationLoader(split='val', subset='tiny')
# Pick a sample
video_id, track_id, start, end, action_class = loader.dataset[0]
# Load PKL
pkl_data = ...
# Test interpolation at various frames
for frame_idx in range(start_frame, end_frame, 5):
    bbox = loader._interpolate_bbox(pkl_data, track_id, frame_idx, fps)
    print(f"Frame {frame_idx}: {bbox}")
```

**Test 2: Compare FPS Modes**
```python
# Test same sample with/without temporal normalization
config.USE_TEMPORAL_NORMALIZATION = False
frames_v1, _ = loader[0]
print(f"Original: {frames_v1.shape}")

config.USE_TEMPORAL_NORMALIZATION = True
frames_v2, _ = loader[0]
print(f"Normalized: {frames_v2.shape}")
```

**Test 3: Visual Validation**
```python
# Visualize bboxes on frames (save as video)
# Compare original vs interpolated bboxes side-by-side
# Check for jumps, drift, or artifacts
```

---

### **Phase 3: Dataset Regeneration & Subset Creation**

#### 3.1 Pipeline Execution

**Step-by-step commands:**
```bash
# 1. Build Normal spans from PKL tracks
python build_normal_spans.py --splits train val --out_dir ./

# 2. Merge actions + Normal with balancing
python merge_dataset.py --splits train val --normal_ratio 0.35

# 3. Build temporal index with interpolation metadata
python build_temporal_index.py --splits train val --target_fps 12

# 4. Generate stratified subsets
python create_subsets.py --strategy stratified --preserve_distribution
```

#### 3.2 New Subset Sizes

**Stratified sampling criteria:**
- Preserve class distribution across subsets
- Max samples per video to avoid overfitting
- Include mix of Normal sources (empty-grounding + non-grounded tracks)
- Diversity: temporal coverage (start/middle/end of videos)

**Proposed sizes:**
```json
{
  "tiny": {
    "videos": 10,
    "samples": ~200,
    "purpose": "quick iteration, smoke tests"
  },
  "small": {
    "videos": 30,
    "samples": ~800,
    "purpose": "hyperparameter tuning"
  },
  "medium": {
    "videos": 100,
    "samples": ~3000,
    "purpose": "model architecture experiments"
  },
  "large": {
    "videos": 300,
    "samples": ~10000,
    "purpose": "full training dry-run"
  },
  "full": {
    "videos": "all",
    "samples": "all",
    "purpose": "final training, evaluation"
  }
}
```

**Output:** Updated `training_subsets.json` with new sizes and metadata.

---

## Additional Improvements & Considerations

### A. Normal Mining Enhancements

1. **Action-adjacent Normal (hard negatives)**
   - Prioritize tracks 2-5s before/after actions
   - These are harder to classify (context-dependent)
   - Helps model learn temporal boundaries

2. **Pose-based filtering**
   - Use bbox aspect ratio to filter non-person tracks
   - Reject if aspect ratio < 0.3 or > 3.0 (too flat/wide)
   - Drop tracks with median bbox too small (<1000 px²)

3. **Multi-scale Normal spans**
   - Sample different durations: short (1-2s), medium (2-4s), long (4-6s)
   - Ensures temporal diversity in Normal class
   - Prevents bias toward specific action durations

4. **Validation purity check**
   - Cross-check Normal spans against train.json annotations
   - Ensure zero overlap with any annotated action
   - Log and visualize suspicious spans for manual review

### B. FPS Normalization Refinements

1. **Adaptive target_fps**
   - Set per-video based on motion (optical flow analysis)
   - High motion → higher fps (12-15), Low motion → lower fps (8-10)
   - Balances temporal detail with compute cost

2. **Bbox smoothing post-interpolation**
   - Apply exponential smoothing (α=0.15) after interpolation
   - Reduces jitter from linear interpolation
   - Existing `compute_smoothed_boxes()` can be reused

3. **Confidence-weighted interpolation**
   - Use detection confidence from PKL to weight interpolation
   - Lower confidence → favor nearest neighbor over interpolation
   - Reduces artifacts from low-quality detections

4. **Temporal augmentation**
   - Add small jitter (±0.1s) to start/end times during training
   - Vary target_fps slightly (±10%) per sample
   - Improves robustness to temporal variations

### C. Quality Assurance & Validation

1. **Visualization script** (`visualize_samples.py`)
   - Sample 50 Normal spans, render bboxes on frames
   - Generate video clips for manual review
   - Flag suspicious samples (large gaps, erratic bboxes)

2. **Class balance metrics**
   - Track per-epoch class distribution
   - Monitor per-class recall during training
   - Adjust sampler weights if imbalance detected

3. **FPS distribution analysis**
   - Histogram of original video FPS
   - Histogram of effective temporal coverage after normalization
   - Ensure uniform distribution post-normalization

4. **Interpolation quality metrics**
   - Count frames with large bbox jumps (>20% size change)
   - Measure smoothness: variance of bbox size over time
   - Validate interpolation against manual annotations (sample)

### D. Loader Integration

**Add config flags to `ClassificationConfig`:**
```python
# Temporal normalization
USE_TEMPORAL_NORMALIZATION = True
TARGET_FPS = 12
MAX_BBOX_GAP_FRAMES = 15
ENABLE_BBOX_INTERPOLATION = True

# Normal sampling strategy
NORMAL_SAMPLING_STRATEGY = 'mixed'  # 'full_frame' | 'bbox_only' | 'mixed'
NORMAL_BBOX_EXPANSION = 0.10  # 10% expansion for Normal bboxes

# Quality thresholds
MIN_BBOX_AREA = 1000  # px²
MAX_BBOX_ASPECT_RATIO = 3.0
MIN_SPAN_DURATION = 1.5  # seconds
MAX_SPAN_DURATION = 10.0  # seconds
```

---

## Execution Plan

### Timeline & Dependencies

```
Week 1: Normal Mining
├─ Day 1-2: Implement build_normal_spans.py
├─ Day 3: Test on tiny split, visualize samples
├─ Day 4: Refine quality filters based on visualization
└─ Day 5: Run full pipeline for train/val

Week 2: FPS Normalization
├─ Day 1-2: Implement bbox interpolation in loader
├─ Day 3: Test with fixed FPS on sample videos
├─ Day 4: Validate bbox quality, adjust max_gap
└─ Day 5: Integrate with temporal index

Week 3: Integration & Validation
├─ Day 1: Regenerate full dataset (actions + Normal)
├─ Day 2: Create stratified subsets
├─ Day 3: Train baseline with new dataset (bbox mode)
├─ Day 4: Enable temporal normalization, retrain
└─ Day 5: Compare metrics, ablation studies

Week 4: Evaluation & Refinement
├─ Day 1-2: Ablation: Normal-only vs mixed sampling
├─ Day 3: Ablation: Different target_fps values (8/10/12/15)
├─ Day 4: Class balance analysis, adjust weights
└─ Day 5: Final validation, documentation
```

### Priority Order

**High Priority (do first):**
1. Normal mining from PKL tracks → fixes distribution mismatch
2. Bbox interpolation for FPS normalization → fairness across videos

**Medium Priority:**
3. Subset regeneration with stratification
4. Quality metrics and visualization tools

**Low Priority (nice-to-have):**
5. Adaptive target_fps
6. Confidence-weighted interpolation

---

## Risk Mitigation

| Risk | Impact | Likelihood | Mitigation |
|------|--------|------------|------------|
| Normal samples overlap actions | Label noise, poor performance | Medium | Add 1s temporal margin + IoU check + manual validation |
| Bbox interpolation artifacts | Poor crops, noisy input | Medium | Cap gap size (15 frames), post-interpolation smoothing |
| Normal dominates training | Class collapse, low action recall | High | Weight sampler, monitor per-class metrics, cap Normal ratio |
| FPS mismatch across splits | Train/val distribution shift | Low | Apply normalization to both splits consistently |
| Low-FPS videos lack frames | Padding artifacts, degraded quality | Medium | Allow frame duplication, enforce min span duration |
| Track ID mismatches | Sample loss, reduced dataset size | Medium | Validate PKL/grounding alignment, log discrepancies |
| Large dataset regen time | Delayed experiments | High | Incremental processing, cache intermediate results |

---

## Success Metrics

**Quantitative:**
- Normal samples: 30-40% of dataset
- Class balance: max deviation <10% from target
- Temporal coverage: mean span duration 2-4s (std <1s)
- Interpolation quality: <5% frames with large bbox jumps
- Dataset size: retain ≥85% of original samples after filtering

**Qualitative:**
- Manual review: ≥95% Normal spans visually clean (no action overlap)
- Model performance: per-class recall >0.7 for all classes
- Generalization: val accuracy within 5% of train accuracy

---

## References & Code Locations

**Existing Scripts:**
- `action_classification/build_frame_index.py`: Current precompute script
- `action_classification/fixed_classification_loader.py`: Current loader with smoothing
- `action_classification/config.py`: Config flags

**New Scripts to Create:**
1. `build_normal_spans.py`: Normal sample mining
2. `merge_dataset.py`: Action + Normal merger with balancing
3. `build_temporal_index.py`: Extended index with interpolation metadata
4. `create_subsets.py`: Stratified subset generation
5. `visualize_samples.py`: Quality check visualization

**Data Files:**
- Input: `split_lookup.pkl`, `train.json`, grounding files, PKL files
- Output: `normal_spans_{split}.json`, `filtered_samples_{split}_v2.json`, `training_subsets.json`
- Index: `precomputed_index_{split}.pkl` (extended)

---

## Next Steps

1. **Review this plan** with stakeholders
2. **Prioritize Phase 1 or 2** based on current model bottlenecks
3. **Prototype** `build_normal_spans.py` on tiny split for validation
4. **Iterate** on quality filters based on visualization
5. **Scale** to full dataset once validated on subset
6. **Train & evaluate** baseline vs improved dataset
7. **Document** findings and update this plan

---

## Hyperparameter Configuration & Tuning Guide

### Overview

This section defines all hyperparameters for the dataset pipeline with clear explanations for tuning. The chosen values prioritize **hard negatives** (bystanders in action scenes) while maintaining label quality.

---

### **Phase 1: Multi-Track Normal Mining**

#### Track Continuity & Span Detection

| Parameter | Value | Range | Explanation |
|-----------|-------|-------|-------------|
| `GAP_THRESHOLD_SEC` | **2.0** | 1.5-3.0 | Max gap (seconds) between frames to consider span continuous. Lower = stricter continuity, more short spans. Higher = tolerates missing frames, longer spans. |
| `MIN_SPAN_DURATION` | **1.5** | 1.0-2.5 | Minimum span length in seconds. Lower = more short clips (quick actions). Higher = only longer sequences (more context). |
| `MAX_SPAN_DURATION` | **10.0** | 8.0-15.0 | Maximum span length. Higher = longer clips but may include multiple behaviors. Lower = focused clips. |

**Tuning Tips:**
- If too many fragmented spans → increase `GAP_THRESHOLD_SEC` to 2.5-3.0
- If Normal samples too short for model → increase `MIN_SPAN_DURATION` to 2.0-2.5
- If spans contain multiple actions → decrease `MAX_SPAN_DURATION` to 8.0

---

#### Multi-Track Logic (KEY FEATURE)

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| `ALLOW_TEMPORAL_OVERLAP` | **True** | **CRITICAL**: Allows bystander tracks to overlap with action timespans. This is the core change that enables hard negative mining. |
| `EXCLUDE_ACTION_TRACK_IDS` | **True** | Only exclude track_ids that appear in grounding (performers). All other tracks in same video/time are Normal candidates. |
| `TEMPORAL_MARGIN_ACTION_TRACK` | **0.5** | Buffer (seconds) around action track timespans only. Smaller than before (was 1.0) since bystanders are allowed to overlap. |
| `ALLOW_BYSTANDER_FULL_OVERLAP` | **True** | Bystanders can fully overlap action timespan. No IoU restriction for non-action tracks. |
| `MIN_SPATIAL_SEPARATION` | **0** | (Optional) Minimum pixel distance between bboxes. Set to 0 (disabled) initially. Enable (e.g., 50px) if bystanders too close to actors. |

**Critical Understanding:**
- **OLD logic**: Excluded all spans overlapping action timespans → missed bystanders
- **NEW logic**: Only exclude track_ids performing actions → captures bystanders in same scene
- This creates **hard negatives**: people in same context but not performing theft

**Tuning Tips:**
- If bystanders look too similar to actors → increase `MIN_SPATIAL_SEPARATION` to 50-100px
- If too few Normal samples → verify `ALLOW_TEMPORAL_OVERLAP=True`
- If action performers leak into Normal → ensure `EXCLUDE_ACTION_TRACK_IDS=True`

---

#### Quality Filters

| Parameter | Value | Range | Explanation |
|-----------|-------|-------|-------------|
| `MIN_VALID_FRAMES` | **6** | 4-8 | Minimum frames with bbox present. Reduced from 8 (was stricter) to allow partial bystanders. |
| `FRAME_COVERAGE_RATIO` | **0.6** | 0.5-0.7 | % of span duration with bbox present. Relaxed from 0.7 for bystanders who may enter/exit scene. |
| `MIN_BBOX_AREA` | **1000** | 800-1500 | Minimum bbox area (px²). Filters distant/small people. Increase for close-up videos, decrease for wide shots. |
| `MAX_BBOX_ASPECT_RATIO` | **3.0** | 2.5-4.0 | Max width/height ratio. Filters non-person shapes (banners, shelves). Typical person: 0.4-2.5. |
| `BBOX_STABILITY_THRESHOLD` | **0.3** | 0.2-0.4 | Max fraction of frames with erratic jumps. Lower = stricter stability. |
| `BBOX_JUMP_THRESHOLD` | **0.5** | 0.4-0.6 | Size change % to consider a "jump". Lower = more sensitive to changes. |

**Tuning Tips:**
- If too many low-quality Normal samples → increase `FRAME_COVERAGE_RATIO` to 0.7, `MIN_VALID_FRAMES` to 8
- If losing too many bystanders → decrease `MIN_VALID_FRAMES` to 5, `FRAME_COVERAGE_RATIO` to 0.55
- If non-person objects in dataset → lower `MAX_BBOX_ASPECT_RATIO` to 2.5
- If jittery crops → decrease `BBOX_STABILITY_THRESHOLD` to 0.2

---

#### Quota Management

| Parameter | Value | Range | Explanation |
|-----------|-------|-------|-------------|
| `MAX_SPANS_PER_TRACK` | **4** | 3-5 | Max Normal spans per track_id. Increased from 3 to allow more bystander diversity. |
| `MAX_NORMAL_PER_VIDEO` | **10** | 8-15 | Max Normal samples per video. Significantly increased (was 5) since action videos now contribute bystanders. |
| `MAX_BYSTANDERS_PER_ACTION` | **3** | 2-5 | Max bystanders per action instance. Prevents overwhelming from crowded scenes. |
| `SPAN_SAMPLING_STRATEGY` | **'distributed'** | 'distributed' \| 'random' \| 'start_middle_end' | How to sample spans per track. 'distributed' = spread evenly over track timeline. |

**Tuning Tips:**
- If crowded scenes dominate → decrease `MAX_BYSTANDERS_PER_ACTION` to 2, `MAX_NORMAL_PER_VIDEO` to 8
- If not enough diversity → increase `MAX_SPANS_PER_TRACK` to 5
- If some videos over-represented → decrease `MAX_NORMAL_PER_VIDEO` to 8

---

#### Normal Source Prioritization

| Source Type | Priority | Time Window | Explanation |
|-------------|----------|-------------|-------------|
| `bystander_during_action` | **3** (highest) | Fully overlaps action | Hardest negatives: people in scene during theft. Most valuable for training. |
| `bystander_before_action` | **2** (medium) | 3s before action | People just before action starts. Good context. |
| `bystander_after_action` | **2** (medium) | 3s after action | People just after action ends. Good context. |
| `empty_grounding_video` | **1** (lowest) | N/A (no actions in video) | Easier negatives: videos without any theft. Still useful for diversity. |

| Parameter | Value | Range | Explanation |
|-----------|-------|-------|-------------|
| `BYSTANDER_BEFORE_WINDOW` | **3.0** | 2.0-5.0 | Seconds before action to consider "before" bystander. |
| `BYSTANDER_AFTER_WINDOW` | **3.0** | 2.0-5.0 | Seconds after action to consider "after" bystander. |

**Tuning Tips:**
- If model struggles with bystanders → increase `bystander_during_action` priority to 4, sample more
- If need more hard negatives → increase `BYSTANDER_BEFORE/AFTER_WINDOW` to 5.0
- If empty-grounding videos needed → increase `empty_grounding_video` priority to 2

---

#### Dataset Balancing

| Parameter | Value | Range | Explanation |
|-----------|-------|-------|-------------|
| `NORMAL_RATIO` | **0.40** | 0.35-0.50 | Target fraction of Normal in dataset. Increased from 0.35 since we have more Normal sources (bystanders). |
| `MIN_NORMAL_COUNT` | **800** | 500-1200 | Minimum Normal samples per split. Ensures sufficient coverage. |
| `BALANCE_STRATEGY` | **'undersample'** | 'undersample' \| 'weighted_sampler' | How to balance classes. 'undersample' = reduce Normal to ratio. 'weighted_sampler' = adjust loss weights during training. |
| `MIN_BYSTANDER_VIDEOS` | **20** | 15-30 | Ensure bystanders come from at least this many videos (diversity). |
| `MIN_EMPTY_GROUNDING_VIDEOS` | **10** | 5-15 | Ensure some Normal from empty-grounding videos (not just bystanders). |

**Tuning Tips:**
- If Normal dominates (>50% of data) → decrease `NORMAL_RATIO` to 0.35, `MAX_NORMAL_PER_VIDEO` to 8
- If action classes have low recall → decrease `NORMAL_RATIO` to 0.35
- If model overfits to specific videos → increase `MIN_BYSTANDER_VIDEOS` to 25-30
- If need more diversity → increase `MIN_EMPTY_GROUNDING_VIDEOS` to 15

---

### **Phase 2: FPS Normalization**

#### Temporal Sampling

| Parameter | Value | Range | Explanation |
|-----------|-------|-------|-------------|
| `TARGET_FPS` | **12** | 8-15 | Fixed sampling rate (frames per second). All samples normalized to this rate. |
| `USE_TEMPORAL_NORMALIZATION` | **True** | True \| False | Enable/disable FPS normalization. Disable for testing original behavior. |
| `ALLOW_FRAME_DUPLICATION` | **True** | True \| False | Allow duplicating frames for short spans or low-FPS videos. |
| `MIN_FRAMES_FOR_DUPLICATION` | **4** | 3-6 | Minimum frames before starting duplication. |

**FPS Selection Guide:**
- **8 fps**: Fast, less temporal detail. Good for static actions (standing, looking).
- **10 fps**: Balanced, moderate detail. Good general-purpose.
- **12 fps**: Recommended. Good temporal detail for most theft actions.
- **15 fps**: High detail, slower. Good for fast motions (running, grabbing).

**Tuning Tips:**
- If motion looks choppy → increase `TARGET_FPS` to 15
- If training too slow → decrease `TARGET_FPS` to 10
- If short actions have too much duplication → decrease `MIN_FRAMES_FOR_DUPLICATION` to 3

---

#### Bbox Interpolation

| Parameter | Value | Range | Explanation |
|-----------|-------|-------|-------------|
| `ENABLE_BBOX_INTERPOLATION` | **True** | True \| False | Enable linear interpolation for missing bbox frames. |
| `MAX_BBOX_GAP_FRAMES` | **15** | 10-20 | Max frames between PKL entries for interpolation. ~0.5s @ 30fps. Larger = more interpolation but potential artifacts. |
| `INTERPOLATION_METHOD` | **'linear'** | 'linear' \| 'nearest' | Method for missing frames. 'linear' = smooth but may drift. 'nearest' = stable but jittery. |
| `SMOOTH_AFTER_INTERPOLATION` | **True** | True \| False | Apply exponential smoothing after interpolation to reduce jitter. |
| `SMOOTHING_ALPHA` | **0.15** | 0.1-0.3 | Smoothing factor. Lower = more smoothing. |

**Tuning Tips:**
- If bbox interpolation has artifacts → decrease `MAX_BBOX_GAP_FRAMES` to 10
- If bboxes jittery → enable `SMOOTH_AFTER_INTERPOLATION`, decrease `SMOOTHING_ALPHA` to 0.10
- If bboxes drift from person → switch `INTERPOLATION_METHOD` to 'nearest'
- If gaps too strict → increase `MAX_BBOX_GAP_FRAMES` to 20

---

### **Phase 3: Subset Configuration**

#### Subset Sizes

```python
SUBSET_CONFIGS = {
    'tiny': {'max_videos': 10, 'target_samples': ~200},
    'small': {'max_videos': 30, 'target_samples': ~800},
    'medium': {'max_videos': 100, 'target_samples': ~3000},
    'large': {'max_videos': 300, 'target_samples': ~10000},
    'full': {'max_videos': None, 'target_samples': None}
}
```

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| `PRESERVE_CLASS_DISTRIBUTION` | **True** | Maintain class ratios across subsets. |
| `MAX_SAMPLES_PER_VIDEO` | **20** | Diversity constraint: max samples from any single video. |
| `STRATIFY_BY_DURATION` | **True** | Balance short/medium/long spans in subsets. |

**Tuning Tips:**
- If subset biased to some videos → decrease `MAX_SAMPLES_PER_VIDEO` to 15
- If class distribution skewed in subset → ensure `PRESERVE_CLASS_DISTRIBUTION=True`

---

### **Recommended Starting Configuration**

```python
# config_dataset.py
# ============ Phase 1: Multi-Track Normal Mining ============

# Track continuity
GAP_THRESHOLD_SEC = 2.0
MIN_SPAN_DURATION = 1.5
MAX_SPAN_DURATION = 10.0

# Multi-track logic (CORE CHANGE)
ALLOW_TEMPORAL_OVERLAP = True           # ← KEY: Allow bystanders during actions
EXCLUDE_ACTION_TRACK_IDS = True         # ← Only exclude action performers
TEMPORAL_MARGIN_ACTION_TRACK = 0.5      # ← Reduced margin (bystanders allowed)
ALLOW_BYSTANDER_FULL_OVERLAP = True     # ← Bystanders can fully overlap
MIN_SPATIAL_SEPARATION = 0              # ← Disabled initially

# Quality filters (slightly relaxed for bystanders)
MIN_VALID_FRAMES = 6                    # ← Reduced from 8
FRAME_COVERAGE_RATIO = 0.6              # ← Reduced from 0.7
MIN_BBOX_AREA = 1000
MAX_BBOX_ASPECT_RATIO = 3.0
BBOX_STABILITY_THRESHOLD = 0.3
BBOX_JUMP_THRESHOLD = 0.5

# Quotas (increased for multiple tracks per video)
MAX_SPANS_PER_TRACK = 4                 # ← Increased from 3
MAX_NORMAL_PER_VIDEO = 10               # ← Increased from 5
MAX_BYSTANDERS_PER_ACTION = 3           # ← New: limit per action
SPAN_SAMPLING_STRATEGY = 'distributed'

# Prioritization (new strategy)
NORMAL_SOURCE_PRIORITIES = {
    'bystander_during_action': 3,       # ← Highest priority
    'bystander_before_action': 2,
    'bystander_after_action': 2,
    'empty_grounding_video': 1,
}
BYSTANDER_BEFORE_WINDOW = 3.0
BYSTANDER_AFTER_WINDOW = 3.0

# Balance (adjusted for more sources)
NORMAL_RATIO = 0.40                     # ← Increased from 0.35
MIN_NORMAL_COUNT = 800                  # ← Increased from 500
BALANCE_STRATEGY = 'undersample'
MIN_BYSTANDER_VIDEOS = 20
MIN_EMPTY_GROUNDING_VIDEOS = 10

# ============ Phase 2: FPS Normalization ============
TARGET_FPS = 12
USE_TEMPORAL_NORMALIZATION = True
ENABLE_BBOX_INTERPOLATION = True
MAX_BBOX_GAP_FRAMES = 15
INTERPOLATION_METHOD = 'linear'
SMOOTH_AFTER_INTERPOLATION = True
SMOOTHING_ALPHA = 0.15

# ============ Phase 3: Subsets ============
PRESERVE_CLASS_DISTRIBUTION = True
MAX_SAMPLES_PER_VIDEO = 20
STRATIFY_BY_DURATION = True
```

---

### **Common Tuning Scenarios**

#### Scenario 1: Too Many Low-Quality Normal Samples
**Symptoms:** Visual review shows blurry, partial, or erratic bboxes  
**Solution:**
```python
MIN_VALID_FRAMES = 8                    # Increase
FRAME_COVERAGE_RATIO = 0.7              # Increase
BBOX_STABILITY_THRESHOLD = 0.2          # Decrease (stricter)
MAX_BYSTANDERS_PER_ACTION = 2           # Decrease
```

#### Scenario 2: Not Enough Normal Samples
**Symptoms:** Normal < 30% of dataset after generation  
**Solution:**
```python
MIN_VALID_FRAMES = 5                    # Decrease
FRAME_COVERAGE_RATIO = 0.55             # Decrease
MAX_NORMAL_PER_VIDEO = 12               # Increase
MAX_SPANS_PER_TRACK = 5                 # Increase
MIN_SPAN_DURATION = 1.0                 # Decrease
```

#### Scenario 3: Normal Dominates Dataset (>50%)
**Symptoms:** Action classes have low recall, model biased to Normal  
**Solution:**
```python
NORMAL_RATIO = 0.35                     # Decrease target ratio
MAX_NORMAL_PER_VIDEO = 8                # Decrease quota
MAX_BYSTANDERS_PER_ACTION = 2           # Decrease
BALANCE_STRATEGY = 'weighted_sampler'   # Use loss weighting instead
```

#### Scenario 4: Bystanders Too Similar to Actors
**Symptoms:** Model confused, high Normal→Action misclassification  
**Solution:**
```python
MIN_SPATIAL_SEPARATION = 50             # Enable spatial filtering
NORMAL_SOURCE_PRIORITIES['bystander_during_action'] = 2  # Lower priority
BYSTANDER_BEFORE_WINDOW = 5.0           # Increase (more before/after, less during)
```

#### Scenario 5: FPS Interpolation Artifacts
**Symptoms:** Bboxes jump, drift, or look unnatural  
**Solution:**
```python
MAX_BBOX_GAP_FRAMES = 10                # Decrease (stricter interpolation)
INTERPOLATION_METHOD = 'nearest'        # Switch to nearest neighbor
SMOOTHING_ALPHA = 0.10                  # More smoothing
```

#### Scenario 6: Training Too Slow
**Symptoms:** Iteration time too high  
**Solution:**
```python
TARGET_FPS = 10                         # Decrease (fewer frames)
MAX_NORMAL_PER_VIDEO = 8                # Reduce dataset size
SUBSET = 'medium'                       # Use smaller subset for iteration
```

---

### **Validation Metrics to Monitor**

After generation, check these metrics to validate hyperparameter choices:

1. **Class Distribution**
   - Target: Normal = 35-45%, other classes balanced
   - If off → adjust `NORMAL_RATIO`, quotas

2. **Normal Source Breakdown**
   - Track how many from each source type (bystander_during/before/after, empty_grounding)
   - Target: 40-60% from bystanders, 40-60% from empty-grounding
   - If skewed → adjust `NORMAL_SOURCE_PRIORITIES`, windows

3. **Span Duration Distribution**
   - Target: Mean 2-4s, std <1.5s
   - If too short → increase `MIN_SPAN_DURATION`
   - If too long → decrease `MAX_SPAN_DURATION`

4. **Video Diversity**
   - Count unique videos per class
   - Target: Normal from ≥30 videos (both bystanders + empty-grounding)
   - If concentrated → decrease `MAX_NORMAL_PER_VIDEO`, increase min video counts

5. **Quality Metrics**
   - % spans with full coverage, stable bboxes
   - Target: ≥90% pass quality filters
   - If low → relax filters or fix data issues

6. **Interpolation Stats** (after Phase 2)
   - % frames interpolated vs exact match
   - Target: <20% interpolated
   - If high → decrease `MAX_BBOX_GAP_FRAMES` or improve PKL data

---

---

## Phase 4: Documentation & Configuration Updates

### 4.1 Config File Updates

**File:** `action_classification/config.py`

Add the following sections after line 36 (`USE_FULL_IMAGE = False`):

```python
# ========== Phase 1: Multi-Track Normal Mining ==========
# Full-Frame Safety
FULL_FRAME_SAFETY_MARGIN = 2.0  # Minimum seconds between Normal and action
                                # for full-frame safety
                                # Range: 1.5-3.0
                                # Higher = safer labels, fewer Normal samples
                                # Lower = more Normal, risk of overlap

# Track continuity
GAP_THRESHOLD_SEC = 2.0
MIN_SPAN_DURATION = 1.5
MAX_SPAN_DURATION = 10.0

# Multi-track logic (CORE CHANGE)
ALLOW_TEMPORAL_OVERLAP = True           # KEY: Allow bystanders during actions
EXCLUDE_ACTION_TRACK_IDS = True         # Only exclude action performers
TEMPORAL_MARGIN_ACTION_TRACK = 0.5      # Reduced margin (bystanders allowed)
ALLOW_BYSTANDER_FULL_OVERLAP = True     # Bystanders can fully overlap
MIN_SPATIAL_SEPARATION = 0              # Disabled initially

# Quality filters (slightly relaxed for bystanders)
MIN_VALID_FRAMES = 6                    # Reduced from 8
FRAME_COVERAGE_RATIO = 0.6              # Reduced from 0.7
MIN_BBOX_AREA = 1000
MAX_BBOX_ASPECT_RATIO = 3.0
BBOX_STABILITY_THRESHOLD = 0.3
BBOX_JUMP_THRESHOLD = 0.5

# Quotas (increased for multiple tracks per video)
MAX_SPANS_PER_TRACK = 4                 # Increased from 3
MAX_NORMAL_PER_VIDEO = 10               # Increased from 5
MAX_BYSTANDERS_PER_ACTION = 3           # New: limit per action
SPAN_SAMPLING_STRATEGY = 'distributed'

# Prioritization (new strategy)
NORMAL_SOURCE_PRIORITIES = {
    'bystander_during_action': 3,       # Highest priority
    'bystander_before_action': 2,
    'bystander_after_action': 2,
    'empty_grounding_video': 1,
}
BYSTANDER_BEFORE_WINDOW = 3.0
BYSTANDER_AFTER_WINDOW = 3.0

# Balance (adjusted for more sources)
NORMAL_RATIO = 0.40                     # Increased from 0.35
MIN_NORMAL_COUNT = 800                  # Increased from 500
BALANCE_STRATEGY = 'undersample'
MIN_BYSTANDER_VIDEOS = 20
MIN_EMPTY_GROUNDING_VIDEOS = 10

# ========== Phase 2: FPS Normalization ==========
# Temporal sampling
USE_TEMPORAL_NORMALIZATION = False      # Enable after Phase 2 implementation
TARGET_FPS = 12                         # Fixed sampling rate (8/10/12/15)
ALLOW_FRAME_DUPLICATION = True          # For short spans/low-FPS videos
MIN_FRAMES_FOR_DUPLICATION = 4

# Bbox interpolation
ENABLE_BBOX_INTERPOLATION = True
MAX_BBOX_GAP_FRAMES = 15                # Max gap for interpolation (~0.5s @ 30fps)
INTERPOLATION_METHOD = 'linear'         # 'linear' | 'nearest'
SMOOTH_AFTER_INTERPOLATION = True
SMOOTHING_ALPHA = 0.15                  # Lower = more smoothing (0.1-0.3)

# ========== Phase 3: Subset Configuration ==========
PRESERVE_CLASS_DISTRIBUTION = True
MAX_SAMPLES_PER_VIDEO = 20
STRATIFY_BY_DURATION = True
```

**Why:** These parameters control all three phases of the dataset improvement pipeline. Start with `USE_TEMPORAL_NORMALIZATION=False` until Phase 2 is tested.

---

### 4.2 README Documentation Update

**Task:** Create comprehensive README that explains:
1. The new dataset management strategy
2. How to run training/evaluation with different modes
3. Model-specific configurations
4. Dataset variant selection (bbox vs full-frame)

---

#### New README Structure

**File:** `action_classification/README.md`

**Sections to Include:**

##### 1. Overview
- Project purpose and goals
- Dataset improvement strategy (Phases 1-3)
- Supported models and architectures

##### 2. Dataset Management
- **Two-Variant Strategy:**
  - Bbox-safe variant (`filtered_samples_{split}_bbox.json`)
  - Full-frame-safe variant (`filtered_samples_{split}_fullframe.json`)
- **Normal Sample Mining:**
  - Bystanders during actions (hard negatives)
  - Bystanders before/after actions
  - Empty-grounding videos
- **FPS Normalization:**
  - Fixed temporal sampling at TARGET_FPS
  - Bbox interpolation for missing frames

##### 3. Quick Start

**Installation:**
```bash
pip install torch torchvision opencv-python boto3 numpy pandas scikit-learn matplotlib seaborn
```

**Training Examples:**

```bash
# ===== BBOX MODE (recommended for maximum performance) =====
# Uses bbox crops, includes hard negatives (bystanders during actions)
# Auto-loads: filtered_samples_train_bbox.json

# Train X3D-M with bboxes (tiny subset for testing)
python train_classification.py --model x3d --model_size M --epochs 10 --batch_size 8 --subset tiny

# Train X3D-M with bboxes (medium subset)
python train_classification.py --model x3d --model_size M --epochs 50 --batch_size 8 --subset medium

# Train X3D-M with bboxes (full dataset)
python train_classification.py --model x3d --model_size M --epochs 100 --batch_size 8 --subset full


# ===== FULL-FRAME MODE (for comparison/ablation) =====
# Uses full frames, excludes temporally overlapping Normal
# Auto-loads: filtered_samples_train_fullframe.json

# Train X3D-M with full-frame (tiny subset)
python train_classification.py --model x3d --model_size M --epochs 10 --batch_size 8 --subset tiny --use_full_image

# Train X3D-M with full-frame (full dataset)
python train_classification.py --model x3d --model_size M --epochs 100 --batch_size 8 --subset full --use_full_image


# ===== OTHER MODELS =====
# All models support both bbox and full-frame modes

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


# ===== RESUME TRAINING =====
python train_classification.py --model x3d --resume_from s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/checkpoint_epoch_50.pth
```

**Evaluation Examples:**

```bash
# ===== EVALUATE BBOX-TRAINED MODELS =====
# Must match training mode (no --use_full_image flag)

# Evaluate X3D-M (bbox mode)
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth

# Evaluate with Grad-CAM visualization
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --enable_cam --cam_samples 10 --cam_output_dir ./cam_outputs


# ===== EVALUATE FULL-FRAME-TRAINED MODELS =====
# Must add --use_full_image flag to match training mode

# Evaluate X3D-M (full-frame mode)
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --use_full_image

# Evaluate with Grad-CAM (full-frame)
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --use_full_image --enable_cam --cam_samples 10


# ===== EVALUATE OTHER MODELS =====

# Evaluate I3D
python evaluate_classification.py --model i3d \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/i3d/best_model.pth

# Evaluate ResNeXt-101
python evaluate_classification.py --model resnext --model_depth 101 \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/resnext101/best_model.pth


# ===== UPLOAD RESULTS TO S3 =====
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --enable_cam --cam_samples 10 --cam_output_dir ./cam_outputs \
  --upload_to_s3 --s3_bucket veesion-data-analyses --s3_prefix sandbox/mohammed/eval_outputs
```

**Automated Training + Evaluation:**

```bash
# ===== USING run_train_then_eval.sh =====
# Edit parameters in script header:
#   MODEL, MODEL_SIZE, EPOCHS, BATCH_SIZE, SUBSET, USE_FULL_IMAGE

# Run in background with nohup
bash run_train_then_eval.sh

# Monitor logs
tail -f logs/train_then_eval_*.log
```

##### 4. Configuration Guide

**Dataset Mode Selection:**

```python
# config.py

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

**FPS Normalization (Phase 2):**

```python
# config.py

# ===== Disable (default until Phase 2 tested) =====
USE_TEMPORAL_NORMALIZATION = False

# ===== Enable (after Phase 2 implementation) =====
USE_TEMPORAL_NORMALIZATION = True
TARGET_FPS = 12                  # Adjust based on motion speed
ENABLE_BBOX_INTERPOLATION = True
MAX_BBOX_GAP_FRAMES = 15
```

**Training Subset Selection:**

```python
# config.py

TRAIN_SUBSET = 'tiny'    # ~200 samples (quick testing)
TRAIN_SUBSET = 'small'   # ~800 samples (hyperparameter tuning)
TRAIN_SUBSET = 'medium'  # ~3000 samples (architecture experiments)
TRAIN_SUBSET = 'large'   # ~10000 samples (full training dry-run)
TRAIN_SUBSET = 'full'    # All samples (final training)
```

##### 5. Model Architecture Details

**X3D (Recommended):**
- Sizes: S, M, XL
- Best balance of speed and accuracy
- Efficient for deployment

**I3D:**
- Classic 3D CNN architecture
- Good generalization
- ImageNet + Kinetics pretrained

**ResNeXt:**
- Depths: 50, 101
- High capacity
- Slower but more accurate

##### 6. Dataset Variants Comparison

| Aspect | Bbox Variant | Full-Frame Variant |
|--------|--------------|-------------------|
| **Normal Sources** | Bystanders (during/before/after) + Empty-grounding | Bystanders (before/after only) + Empty-grounding |
| **Hard Negatives** | ✅ Includes bystanders during actions | ❌ Excludes temporally overlapping |
| **Label Quality** | ⚠️ Requires bbox crops | ✅ Clean temporal separation |
| **Dataset Size** | ~40% Normal | ~33% Normal |
| **Use Case** | Production training | Ablation/visualization |
| **Auto-Selected When** | `USE_FULL_IMAGE=False` | `USE_FULL_IMAGE=True` |

##### 7. Troubleshooting

**Problem: Import errors**
```bash
# Set PYTHONPATH
export PYTHONPATH=/home/ec2-user:$PYTHONPATH
python action_classification/train_classification.py ...
```

**Problem: Size mismatch error during evaluation**
```python
# Ensure NUM_CLASSES in config.py matches checkpoint
# Current: NUM_CLASSES = 4
```

**Problem: Video cache filling disk**
```python
# In loader, adjust cache size
max_cache_size_gb = 10  # Reduce if needed
```

**Problem: Grad-CAM visualization too faint**
```python
# In evaluate_classification.py, adjust overlay parameters
# Already tuned to heat_alpha=0.8, img_alpha=0.2, gamma=0.7
```

##### 8. Performance Benchmarks

| Model | Size | Batch | Speed (samples/s) | Accuracy | Notes |
|-------|------|-------|-------------------|----------|-------|
| X3D-S | Small | 16 | ~45 | TBD | Fast iteration |
| X3D-M | Medium | 8 | ~22 | TBD | Recommended |
| X3D-XL | Large | 4 | ~12 | TBD | Best accuracy |
| I3D | - | 8 | ~18 | TBD | Classic baseline |
| ResNeXt-50 | - | 8 | ~15 | TBD | High capacity |
| ResNeXt-101 | - | 4 | ~8 | TBD | Highest capacity |

##### 9. Dataset Generation Pipeline

**Phase 1: Normal Sample Mining**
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
```

**Phase 2: FPS Normalization (Optional)**
```bash
# Build temporal index with interpolation metadata
python build_temporal_index.py --splits train val --target_fps 12
```

**Phase 3: Subset Creation**
```bash
# Generate stratified subsets
python create_subsets.py --strategy stratified --preserve_distribution
```

##### 10. Validation Workflow

**Step 1: Verify dataset variants**
```bash
# Check both variants generated
ls -lh filtered_samples_*_bbox.json
ls -lh filtered_samples_*_fullframe.json

# Check statistics
cat dataset_variants_stats_train.json
```

**Step 2: Quick training test (tiny subset)**
```bash
# Test bbox mode
python train_classification.py --model x3d --subset tiny --epochs 3

# Test full-frame mode
python train_classification.py --model x3d --subset tiny --epochs 3 --use_full_image
```

**Step 3: Visualize samples**
```bash
# Generate Grad-CAM for 20 samples
python evaluate_classification.py --model x3d \
  --checkpoint s3://.../best_model.pth \
  --enable_cam --cam_samples 20 --cam_output_dir ./validation_cams
```

**Step 4: Compare variants**
```bash
# Train same model on both variants
# Compare: accuracy, per-class recall, confusion matrices
```

##### 11. References

- **Dataset Plan:** See `dataset_plan.md` for detailed pipeline design
- **Loader Implementation:** `fixed_classification_loader.py`
- **Configuration:** `config.py`
- **Automation Script:** `run_train_then_eval.sh`

---

#### Implementation Steps

**Step 1: Review Old README**
```bash
# Read current README to identify sections to preserve
cat action_classification/README.md > README_backup.md
```

**Step 2: Create New README**
- Use template above as base
- Add project-specific details
- Include actual performance numbers once available
- Update examples with correct S3 paths

**Step 3: Update References**
- Link to `dataset_plan.md` for pipeline details
- Link to `config.py` for parameter tuning
- Add troubleshooting section based on common issues

**Step 4: Validation**
- Test all command examples
- Verify links and file paths
- Run linter on markdown

---

### 4.3 Additional Documentation Files

**Create these supporting docs:**

1. **`QUICKSTART.md`**: 5-minute getting started guide
2. **`DATASET_VARIANTS.md`**: Deep dive into bbox vs full-frame trade-offs
3. **`HYPERPARAMETERS.md`**: Detailed tuning guide (extracted from dataset_plan.md)
4. **`TROUBLESHOOTING.md`**: Common issues and solutions
5. **`CHANGELOG.md`**: Track dataset and code version changes

---

### 4.4 Config File Change Summary

**Required Changes to `config.py`:**

✅ **Already Present:**
- `USE_FULL_IMAGE = False` (line 36)
- `NUM_CLASSES = 4` (line 12)
- `ACTION_IDS` mapping (lines 82-87)

❌ **Need to Add (Phase 1 & 2 Parameters):**
- Multi-track Normal mining config (~40 lines)
- FPS normalization config (~10 lines)  
- Subset configuration (~3 lines)

**Total New Lines:** ~53 lines to add after line 36

**Backward Compatibility:**
- All new parameters have defaults
- Loader uses `getattr()` with fallbacks
- Old code continues to work without changes

---

### 4.5 Documentation Checklist

Before considering Phase 4 complete:

- [ ] Add Phase 1 & 2 config parameters to `config.py`
- [ ] Backup old README: `cp README.md README_backup.md`
- [ ] Create new README with updated content
- [ ] Test all training examples in new README
- [ ] Test all evaluation examples in new README
- [ ] Verify automated script examples work
- [ ] Create `QUICKSTART.md` for 5-minute setup
- [ ] Update `dataset_plan.md` with any learnings
- [ ] Add inline code comments for new loader methods
- [ ] Document any gotchas or edge cases discovered

---

**Last Updated:** 2025-10-16  
**Status:** Planning Phase → Ready for Implementation  
**Next Milestone:** Implement Phase 1 (Multi-Track Normal Mining) → Test on tiny subset → Update documentation with results
