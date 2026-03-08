"""
Configuration file for Action Classification
"""
import os
from typing import Dict

class ClassificationConfig:
    """Configuration class for action classification"""
    
    # Model parameters
    # Enable 4-class setup including 'Normal'
    NUM_CLASSES = 4
    MODEL_TYPE = 'x3d'  # 'x3d', 'i3d', 'resnext', 'vit'
    MODEL_SIZE = 'M'  # For X3D: 'S', 'M', 'XL'
    MODEL_DEPTH = 50  # For ResNeXt: 50, 101
    
    # ViT parameters
    VIT_MODEL_NAME = 'ViT-L-14-336'  # ViT model name
    VIT_PRETRAINED = 'openai'  # Pretrained weights
    VIT_PRETRAINED_PATH = 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/vit_l14_336.pt'
    VIT_SSL_CHECKPOINT = 's3://veesion-data-analyses/data-ds-sandbox/mohammed/ssl-simclr-debug/checkpoints/last.pt'  # SSL checkpoint path
    VIT_FREEZE_BACKBONE = False  # Whether to freeze ViT backbone
    
    # Training parameters
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    EPOCHS = 100
    DROPOUT = 0.5
    
    # Data parameters
    WORK_MEMORY_LENGTH = 16  # Number of frames per sample
    WORK_MEMORY_SAMPLE_RATE = 1  # Frame sampling rate
    FRAME_SIZE = (224, 224)
    NUM_WORKERS = 8
    # Whether to ignore bboxes and use full-frame sampling
    USE_FULL_IMAGE = False
    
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
    USE_TEMPORAL_NORMALIZATION = True       # Enable to use fixed FPS sampling
    TARGET_FPS = 7                          # Fixed sampling rate (8/10/12/15)
    ALLOW_FRAME_DUPLICATION = True          # For short spans/low-FPS videos
    MIN_FRAMES_FOR_DUPLICATION = 4
    
    # Bbox interpolation (automatic when USE_TEMPORAL_NORMALIZATION=True)
    # Note: ENABLE_BBOX_INTERPOLATION is now automatic - it's always True when
    #       USE_TEMPORAL_NORMALIZATION=True because fixed FPS requires interpolation
    MAX_BBOX_GAP_FRAMES = 15                # Max gap for interpolation (~0.5s @ 30fps)
    INTERPOLATION_METHOD = 'linear'         # 'linear' | 'nearest'
    SMOOTH_AFTER_INTERPOLATION = True       # Smooth interpolated bboxes
    SMOOTHING_ALPHA = 0.15                  # Lower = more smoothing (0.1-0.3)
    
    # ========== Phase 3: Subset Configuration ==========
    PRESERVE_CLASS_DISTRIBUTION = True
    MAX_SAMPLES_PER_VIDEO = 20
    STRATIFY_BY_DURATION = True
    
    # Data split parameters
    TRAIN_SUBSET = 'full'  # 'tiny', 'small', 'medium', 'large', 'xlarge', 'full'
    USE_SPLIT_LOADER = True  # Use improved loader with split support
    
    # S3 configuration
    SOURCE_BUCKET = 'scalable-training-dataset'
    OUTPUT_BUCKET = 'veesion-data-analyses'
    PREFIX_GROUNDING = 'gemini_fine_tuning/32k/grounding_results/'
    PREFIX_RESULTS = 'gemini_fine_tuning/32k/people_masks/'
    PREFIX_VIDEOS = 'Simone_28_full/videos'
    ANNOTATION_FILE = 'train.json'
    
    # Label directories for train/val split (using OUTPUT_BUCKET)
    TRAIN_LABEL_DIR = 'sandbox/mohammed/labels/train/'
    VAL_LABEL_DIR = 'sandbox/mohammed/labels/val/'
    PREFIX_LABELS = 'sandbox/mohammed/labels/'  # Labels prefix for OUTPUT_BUCKET
    
    # Pretrained model paths (all using S3)
    X3D_PRETRAINED_PATH = 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/x3d_multigrid_kinetics_fb_pretrained.pt'
    I3D_PRETRAINED_PATH = 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/rgb_imagenet.pt'
    RESNEXT_PRETRAINED_PATH = 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/resnext-101-kinetics.pth'
    
    # S3 checkpoint paths (S3 only, no local storage)
    #S3_CHECKPOINT_BASE = 's3://veesion-data-analyses/sandbox/mohammed/checkpoints'
    S3_CHECKPOINT_BASE = 's3://veesion-data-analyses/sandbox/mohammed/checkpoints/experiment_1'
    
    # Normalization parameters
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # Action class mapping
    # Full 9-class mapping (kept for later use)
    # ACTION_IDS = {
    #     'Normal': 0,
    #     'Dissimulation sac': 1,
    #     'Dissimulation haut du corps': 2,
    #     'geste bizarre': 3,
    #     'Dissimulation bas du corps': 4,
    #     'Prise en rafale': 5,
    #     'Regards bizarres': 6,
    #     'Consommation sur place': 7,
    #     'Deblisterage': 8
    # }

    # 4-class mapping including Normal
    ACTION_IDS = {
        'Normal': 0,
        'Dissimulation sac': 1,
        'Dissimulation haut du corps': 2,
        'Dissimulation bas du corps': 3
    }
    
    # Reverse mapping for class names
    ID_TO_ACTION = {v: k for k, v in ACTION_IDS.items()}
    
    @classmethod
    def get_model_config(cls):
        """Get model configuration"""
        config = {
            'num_classes': cls.NUM_CLASSES,
            'dropout': cls.DROPOUT
        }
        
        if cls.MODEL_TYPE == 'x3d':
            config.update({
                'model_size': cls.MODEL_SIZE,
                'pretrained_path': cls.X3D_PRETRAINED_PATH
            })
        elif cls.MODEL_TYPE == 'i3d':
            config.update({
                'pretrained_path': cls.I3D_PRETRAINED_PATH
            })
        elif cls.MODEL_TYPE == 'resnext':
            config.update({
                'model_depth': cls.MODEL_DEPTH,
                'pretrained_path': cls.RESNEXT_PRETRAINED_PATH
            })
        elif cls.MODEL_TYPE == 'vit':
            config.update({
                'model_name': cls.VIT_MODEL_NAME,
                'pretrained': cls.VIT_PRETRAINED,
                'ssl_checkpoint_path': cls.VIT_SSL_CHECKPOINT,
                'freeze_backbone': cls.VIT_FREEZE_BACKBONE
            })
        
        return config
    
    @classmethod
    def get_checkpoint_paths(cls, model_type: str, model_size: str = 'M', model_depth: int = 50) -> Dict[str, str]:
        """Get checkpoint paths for a model (S3 only)"""
        if model_type == 'x3d':
            model_name = f'x3d_{model_size.lower()}'
        elif model_type == 'i3d':
            model_name = 'i3d'
        elif model_type == 'resnext':
            model_name = f'resnext{model_depth}'
        elif model_type == 'vit':
            model_name = 'vit_l14_336'
        else:
            model_name = f'{model_type}_{model_size.lower()}'
        
        return {
            's3_base': f"{cls.S3_CHECKPOINT_BASE}/{model_name}",
            'best_model_s3': f"{cls.S3_CHECKPOINT_BASE}/{model_name}/best_model.pth"
        }
    
    @classmethod
    def get_data_config(cls):
        """Get data configuration"""
        return {
            'work_memory_length': cls.WORK_MEMORY_LENGTH,
            'work_memory_sample_rate': cls.WORK_MEMORY_SAMPLE_RATE,
            'frame_size': cls.FRAME_SIZE,
            'mean': cls.MEAN,
            'std': cls.STD
        }
    
    @classmethod
    def get_training_config(cls):
        """Get training configuration"""
        return {
            'batch_size': cls.BATCH_SIZE,
            'learning_rate': cls.LEARNING_RATE,
            'weight_decay': cls.WEIGHT_DECAY,
            'epochs': cls.EPOCHS,
            'num_workers': cls.NUM_WORKERS
        }
    
    @classmethod
    def get_frame_size(cls):
        """Get frame size based on model type"""
        if cls.MODEL_TYPE == 'vit':
            # Extract size from model name (e.g., 'ViT-L-14-336' -> 336)
            if '336' in cls.VIT_MODEL_NAME:
                return (336, 336)
            elif '224' in cls.VIT_MODEL_NAME:
                return (224, 224)
            else:
                return (224, 224)  # Default for ViT
        elif cls.MODEL_TYPE == 'resnext':
            return (112, 112)  # ResNeXt prefers 112x112
        else:  # x3d, i3d
            return (224, 224)
