# Action Classification System

A deep learning system for **single-label action classification** in videos using multiple backbone architectures (X3D, I3D, ResNeXt).

## 🎯 Project Overview

This project implements action classification where each video segment is assigned to **one action class** from a predefined set. The system supports multiple architectures:

- **X3D**: Efficient 3D CNN for video understanding
- **I3D**: Inflated 3D ConvNet for action recognition  
- **ResNeXt**: 3D ResNeXt for video classification

## 📊 Evaluation Metrics

### **Primary Metric: Accuracy**
- ✅ **Single-label classification** - one action per video clip
- ✅ **Threshold-independent** - uses softmax activation
- ✅ **Simple and intuitive** - percentage of correct predictions
- ✅ **Range**: 0.0 to 1.0 (higher is better)

### **Secondary Metrics: Per-class Analysis**
- ✅ **Precision**: True positives / (True positives + False positives)
- ✅ **Recall**: True positives / (True positives + False negatives)  
- ✅ **F1-Score**: Harmonic mean of precision and recall
- ✅ **Confusion Matrix**: Visual representation of predictions vs ground truth

### **Why Accuracy is Sufficient:**
- **Single-label task** - no need for ranking or threshold selection
- **Softmax activation** - automatically handles probability normalization
- **Clip-level evaluation** - not frame-dependent like detection tasks
- **Intuitive interpretation** - easy to understand and compare models

## 🏗️ Architecture

```
Input Video Segment (B, T, C, H, W) 
    ↓
Backbone (X3D/I3D/ResNeXt)
    ↓
Global Average Pooling
    ↓
Linear Classifier
    ↓
Softmax Activation
    ↓
Output (B, num_classes) - Single action class
```

## 📁 Project Structure

```
action_classification/
├── models.py                        # Unified model classes
├── action_classification_loader.py  # Data loader
├── config.py                        # Configuration
├── train_classification.py          # Training script
├── evaluate_classification.py       # Evaluation script
├── x3d_model.py                     # X3D implementation
├── pytorch_i3d.py                   # I3D implementation
├── resnext_pruned.py                # ResNeXt implementation
└── README.md                        # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
pip install torch torchvision opencv-python boto3 numpy pandas scikit-learn matplotlib seaborn
```

### 2. Data Preparation

Organize your data with the following structure:

```
S3 Bucket:
├── grounding_results/
│   ├── video1mp4_results.json
│   └── ...
├── people_masks/
│   ├── video1.pkl
│   └── ...
├── videos/
│   ├── video1.mp4
│   └── ...
└── train.json (annotation file)
```

**Data Format:**
- **Videos**: MP4 format
- **Grounding Results**: JSON files with track_id and timespan
- **People Masks**: PKL files with bbox data
- **Annotations**: JSON file mapping videos to action classes

### 3. Configuration

Edit `config.py` to match your setup:

```python
class ClassificationConfig:
    NUM_CLASSES = 9
    MODEL_TYPE = 'x3d'  # 'x3d', 'i3d', 'resnext'
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    
    # Pretrained model paths
    X3D_PRETRAINED_PATH = '../pretrained_models/x3d_multigrid_kinetics_fb_pretrained.pt'
    I3D_PRETRAINED_PATH = '../pretrained_models/rgb_imagenet.pt'
    RESNEXT_PRETRAINED_PATH = 's3://veesion-weights/pretrained_models/resnext-101-kinetics.pth'
    # ... other parameters
```

**Note**: ResNeXt pretrained weights will be automatically downloaded from S3 if needed.

### 4. Training

All checkpoints are automatically saved to S3: `s3://veesion-data-analyses/sandbox/mohammed/checkpoints/{model_name}/`

```bash
# Train X3D-S model
python train_classification.py --model x3d --model_size S --epochs 100 --batch_size 8

# Train X3D-M model (default)
python train_classification.py --model x3d --model_size M --epochs 100 --batch_size 8

# Train X3D-XL model
python train_classification.py --model x3d --model_size XL --epochs 100 --batch_size 8

# Train I3D model
python train_classification.py --model i3d --epochs 100 --batch_size 8

# Train ResNeXt-50 model
python train_classification.py --model resnext --model_depth 50 --epochs 100 --batch_size 8

# Train ResNeXt-101 model
python train_classification.py --model resnext --model_depth 101 --epochs 100 --batch_size 8

# Train ViT-L-14-336 model
python train_classification.py --model vit --epochs 100 --batch_size 8

# Train ViT with SSL checkpoint
python train_classification.py --model vit --ssl_checkpoint_path /path/to/ssl/checkpoint.pt --epochs 100 --batch_size 8

# Resume training from checkpoint
python train_classification.py --model x3d --resume_from s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/checkpoint_epoch_50.pth
```

### 5. Evaluation

```bash
# Evaluate X3D model (validation split, full subset)
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth

# Evaluate I3D model
python evaluate_classification.py --model i3d \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/i3d/best_model.pth

# Evaluate ResNeXt model
python evaluate_classification.py --model resnext --model_depth 101 \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/resnext101/best_model.pth

# Evaluate ViT model
python evaluate_classification.py --model vit \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/vit_l14_336/best_model.pth

# Evaluate with custom data path (if needed)
python evaluate_classification.py --model x3d --data_path /path/to/custom/data \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth
```

#### Grad-CAM visualization (optional)

Generate class activation maps to see spatial focus:

```bash
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --enable_cam --cam_samples 3 --cam_output_dir ./cam_outputs --cam_use_predicted
```

- `--enable_cam`: turn on Grad-CAM generation
- `--cam_samples`: number of validation samples to visualize (default 3)
- `--cam_output_dir`: output directory for CAM images (default `./cam_outputs`)
- `--cam_use_predicted`: use predicted class (omit to use ground-truth)

Outputs: images `cam_sample_*.png` concatenating several frames with CAM overlay.

#### Upload evaluation outputs to S3 (optional)

Automatically upload confusion matrix, training curves (if present), CAM images, and metrics JSON to S3:

```bash
python evaluate_classification.py --model x3d --model_size M \
  --checkpoint s3://veesion-data-analyses/sandbox/mohammed/checkpoints/x3d_m/best_model.pth \
  --enable_cam --cam_samples 3 --cam_output_dir ./cam_outputs \
  --upload_to_s3 --s3_bucket veesion-data-analyses --s3_prefix sandbox/mohammed/eval_outputs
```

- Files uploaded under a timestamped folder at `s3://<bucket>/<prefix>/<UTC_timestamp>/`
- Includes (if available): `confusion_matrix.png`, `training_curves.png`, `evaluation_metrics.json`, and CAM images.

## 🎯 Supported Models

### X3D (Recommended)
- **Efficient**: Optimized for mobile deployment
- **Accurate**: State-of-the-art performance
- **Sizes**: S, M, XL variants

```python
model = create_model('x3d', num_classes=9, model_size='M')
```

### I3D
- **Classic**: Well-established architecture
- **Pretrained**: ImageNet + Kinetics weights
- **Robust**: Good generalization

```python
model = create_model('i3d', num_classes=9)
```

### ResNeXt
- **Deep**: 50 or 101 layers
- **Pruned**: Optimized for efficiency
- **Flexible**: Various depth options

```python
model = create_model('resnext', num_classes=9, model_depth=50)
```

## 📊 Data Loader

### Data Loaders

#### ActionClassificationLoader (Original)

**Features:**
- Loads video segments from S3
- Crops frames using bounding boxes
- Applies data augmentation
- Handles multiple action classes
- **No train/val split support**

**Usage:**
```python
from action_classification_loader import ActionClassificationLoader

loader = ActionClassificationLoader(
    label_dir='train',
    work_memory_length=16,
    work_memory_sample_rate=1,
    transform=transforms
)
```

#### ImprovedActionClassificationLoaderWithSplit (Recommended)

**Features:**
- ✅ **Train/Val Split Support** - Automatically loads from correct split
- ✅ **Subset Training** - Train on smaller subsets for experimentation
- ✅ **Fast Lookup** - O(1) video lookup using pickle files
- ✅ **Memory Efficient** - Video caching with automatic cleanup
- ✅ **Error Handling** - Robust error handling with dummy samples
- ✅ **Bbox Expansion** - Automatically expands small bounding boxes by 10% for better cropping
- ✅ **Backward Compatible** - Same interface as original loader

**Usage:**
```python
from improved_classification_loader_with_split import ImprovedActionClassificationLoaderWithSplit

# Training with small subset
train_loader = ImprovedActionClassificationLoaderWithSplit(
    split='train',
    subset='small',  # 'tiny', 'small', 'medium', 'large', 'xlarge', 'full'
    work_memory_length=16,
    work_memory_sample_rate=1,
    transform=transform
)

# Validation with full dataset
val_loader = ImprovedActionClassificationLoaderWithSplit(
    split='val',
    subset='full',  # Always use full validation set
    work_memory_length=16,
    work_memory_sample_rate=1,
    transform=transform
)
```

**Subset Sizes:**
- `tiny`: 1% (~164 videos) - Quick testing
- `small`: 5% (~821 videos) - Fast experimentation  
- `medium`: 10% (~1643 videos) - Development
- `large`: 25% (~4108 videos) - Pre-training
- `xlarge`: 50% (~8216 videos) - Large experiments
- `full`: 100% (~16433 videos) - Full training

**Bbox Expansion Feature:**
The loaders automatically expand small bounding boxes by 10% in both width and height to improve cropping quality:
- **Problem**: Some bounding boxes are very small, leading to poor crop quality
- **Solution**: Automatically expand bboxes by 10% while clipping to image boundaries
- **Benefit**: Better context around the person for more robust action classification

**Data Flow:**
1. Load grounding results (track_id, timespan)
2. Load annotations (action class mapping)
3. Load video and extract frames
4. Crop frames using bounding boxes
5. Apply transforms and return tensors

## 🎯 Action Classes

The system supports 9 action classes:

```python
ACTION_IDS = {
    'Normal': 0, 
    'Dissimulation sac': 1, 
    'Dissimulation haut du corps': 2, 
    'geste bizarre': 3, 
    'Dissimulation bas du corps': 4, 
    'Prise en rafale': 5, 
    'Regards bizarres': 6, 
    'Consommation sur place': 7, 
    'Deblisterage': 8
}
```

## 📈 Evaluation Metrics

### Primary Metrics

1. **Accuracy**: Overall classification accuracy
2. **Per-Class Precision**: Precision for each action class
3. **Per-Class Recall**: Recall for each action class
4. **F1-Score**: Harmonic mean of precision and recall

### Additional Metrics

- **Confusion Matrix**: Detailed class-wise performance
- **Top-K Accuracy**: Accuracy considering top-K predictions
- **Class Distribution**: Analysis of class imbalance

## 🔧 Configuration

### Model Parameters

```python
# Model selection
MODEL_TYPE = 'x3d'        # 'x3d', 'i3d', 'resnext'
MODEL_SIZE = 'M'          # For X3D: 'S', 'M', 'XL'
MODEL_DEPTH = 50          # For ResNeXt: 50, 101

# Training parameters
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
EPOCHS = 100
DROPOUT = 0.5
```

### Data Parameters

```python
WORK_MEMORY_LENGTH = 16      # Number of frames per sample
WORK_MEMORY_SAMPLE_RATE = 1  # Frame sampling rate
FRAME_SIZE = (224, 224)      # Input frame size
```

## 🚀 Usage Examples

### Basic Training

#### Using Original Loader
```python
from models import create_model
from action_classification_loader import ActionClassificationLoader
from config import ClassificationConfig

# Create model
model = create_model('x3d', num_classes=9)

# Create data loader
loader = ActionClassificationLoader(
    label_dir='train',
    work_memory_length=16,
    work_memory_sample_rate=1
)

# Train model
trainer = ActionClassificationTrainer(ClassificationConfig)
trainer.train(100)
```

#### Using Improved Loader with Split Support (Recommended)
```python
from models import create_model
from improved_classification_loader_with_split import ImprovedActionClassificationLoaderWithSplit
from config import ClassificationConfig

# Configure split support
ClassificationConfig.USE_SPLIT_LOADER = True
ClassificationConfig.TRAIN_SUBSET = 'small'  # Use small subset for testing

# Create model
model = create_model('x3d', num_classes=9)

# Train model (automatically uses improved loader)
trainer = ActionClassificationTrainer(ClassificationConfig)
trainer.train(100)
```

#### Command Line Training with Subsets
```bash
# Train with small subset (5% of data)
python train_classification.py --model x3d --subset small --epochs 50

# Train with medium subset (10% of data)  
python train_classification.py --model x3d --subset medium --epochs 100

# Train with full dataset
python train_classification.py --model x3d --subset full --epochs 200

# Disable split loader (use original)
python train_classification.py --model x3d --no-use_split_loader
```

### Model Evaluation

```python
from evaluate_classification import evaluate_model

# Evaluate model
metrics = evaluate_model(model, data_loader)

print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"Per-class metrics: {metrics['classification_report']}")
```

### Custom Model

```python
# Create custom X3D model
model = X3DClassifier(
    num_classes=9,
    model_size='XL',
    pretrained_path='path/to/weights.pt',
    dropout=0.3
)

# Create custom I3D model
model = I3DClassifier(
    num_classes=9,
    pretrained_path='path/to/i3d_weights.pt'
)
```

## 📊 Training Output

### Per Batch (every 10 batches)
```
Epoch 1, Batch 0, Loss: 2.1972
Epoch 1, Batch 10, Loss: 1.8456
```

### Per Epoch
```
Epoch 1 - Train Loss: 1.6234, Train Acc: 0.3125, Val Loss: 1.5891, Val Acc: 0.3750
Epoch 2 - Train Loss: 1.2678, Train Acc: 0.4567, Val Loss: 1.2432, Val Acc: 0.5123
```

### Per-Class Metrics (every 10 epochs)
```
Per-class validation metrics:
  Normal: Precision=0.750, Recall=0.600, F1=0.667
  Dissimulation sac: Precision=0.500, Recall=0.400, F1=0.444
  ...
```

## 🛠️ Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   pip install torch torchvision opencv-python boto3
   ```

2. **S3 Access Issues**
   - Verify AWS credentials
   - Check bucket permissions
   - Ensure correct file paths

3. **Memory Issues**
   - Reduce batch size
   - Use gradient checkpointing
   - Clear GPU memory

4. **Data Loading Issues**
   - Check video file formats
   - Verify JSON/PKL file structure
   - Ensure bbox data is valid

### Performance Tips

1. **Use appropriate model size** for your hardware
2. **Enable mixed precision** training
3. **Use multiple workers** for data loading
4. **Monitor GPU memory** usage
5. **Use SSD storage** for faster I/O

## 📝 Data Format Details

### Video Files
- **Format**: MP4
- **Resolution**: Any (resized to 224x224)
- **Color**: RGB

### Grounding Results (JSON)
```json
[
  {
    "track_id": 1,
    "timespan": [10.5, 15.2]
  }
]
```

### People Masks (PKL)
```python
{
  frame_idx: {
    track_id: (bbox, confidence, class_id)
  }
}
```

### Annotations (JSON)
```json
{
  "video1.mp4": {
    "actions_timespans": {
      "Normal": [[10.5, 15.2]]
    }
  }
}
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- X3D model from Facebook Research
- I3D model from DeepMind
- ResNeXt implementation
- Kinetics dataset for pretrained weights

---

**Happy Action Classifying! 🎬🎯**
