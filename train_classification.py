"""
Training script for Action Classification
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
from typing import Dict, Any
import argparse
import os
import json
from datetime import datetime
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

from models import create_model
from action_classification_loader import ActionClassificationLoader
from fixed_classification_loader import FixedActionClassificationLoader
from config import ClassificationConfig
from checkpoint_utils import create_checkpoint_manager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ActionClassificationTrainer:
    """Trainer class for action classification"""
    
    def __init__(self, config: ClassificationConfig, model_type: str = None, 
                 model_size: str = None, model_depth: int = None, 
                 data_path: str = None, resume_from: str = None,
                 use_full_image: bool = None):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Override config with command line arguments
        if model_type:
            self.config.MODEL_TYPE = model_type
        if model_size:
            self.config.MODEL_SIZE = model_size
        if model_depth:
            self.config.MODEL_DEPTH = model_depth
        if data_path:
            self.config.DATA_PATH = data_path
        if use_full_image is not None:
            self.config.USE_FULL_IMAGE = use_full_image
        
        # Initialize checkpoint manager
        print("Creating checkpoint manager...")
        self.checkpoint_manager = create_checkpoint_manager()
        print("Checkpoint manager created successfully")
        
        # Get model name for checkpoint paths
        print("Getting model name...")
        self.model_name = self._get_model_name()
        print(f"Model name: {self.model_name}")
        
        # Initialize model
        print("Creating model...")
        self.model = self._create_model()
        print("Model created successfully")
        print("Creating optimizer...")
        self.optimizer = self._create_optimizer()
        print("Optimizer created successfully")
        print("Creating criterion...")
        self.criterion = self._create_criterion()
        print("Criterion created successfully")
        
        # Initialize data loaders
        self.train_loader = self._create_data_loader(train=True)
        self.val_loader = self._create_data_loader(train=False)
        
        # Resume from checkpoint if specified
        self.start_epoch = 0
        self.best_val_accuracy = 0.0
        if resume_from:
            self._resume_from_checkpoint(resume_from)

    def _export_config(self) -> dict:
        """Return a plain-serializable copy of the config (avoids mappingproxy)."""
        allowed_scalar_types = (str, int, float, bool, type(None))

        def to_plain(obj):
            if isinstance(obj, allowed_scalar_types):
                return obj
            if isinstance(obj, (list, tuple)):
                return [to_plain(x) for x in obj]
            if isinstance(obj, dict):
                return {str(k): to_plain(v) for k, v in obj.items()}
            return str(obj)

        plain = {}
        for key in dir(self.config):
            if key.startswith('__'):
                continue
            try:
                value = getattr(self.config, key)
            except Exception:
                continue
            if callable(value):
                continue
            plain[key] = to_plain(value)
        return plain
    
    def _create_model(self) -> nn.Module:
        """Create the classification model"""
        model_config = self.config.get_model_config()
        
        # Handle S3 paths for ResNeXt
        if (self.config.MODEL_TYPE == 'resnext' and 
            model_config.get('pretrained_path', '').startswith('s3://')):
            print(f"S3 path detected for ResNeXt: {model_config['pretrained_path']}")
            print("Please download the model locally first or update the path")
            # You can add S3 download logic here if needed
            model_config['pretrained_path'] = None  # Use random initialization
        
        model = create_model(self.config.MODEL_TYPE, **model_config)
        model = model.to(self.device)
        return model
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer"""
        return optim.Adam(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
    
    def _create_criterion(self) -> nn.Module:
        """Create loss function for classification"""
        return nn.CrossEntropyLoss()
    
    def _create_data_loader(self, train: bool = True) -> DataLoader:
        """Create data loader"""
        from torchvision import transforms
        
        # Get model-specific frame size
        frame_size = self.config.get_frame_size()
        
        # Create transforms
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(frame_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.config.MEAN, std=self.config.STD),
        ])
        
        # Use improved loader with split support if enabled
        if self.config.USE_SPLIT_LOADER:
            dataset = FixedActionClassificationLoader(
                split='train' if train else 'val',
                subset=self.config.TRAIN_SUBSET if train else 'full',
                work_memory_length=self.config.WORK_MEMORY_LENGTH,
                work_memory_sample_rate=self.config.WORK_MEMORY_SAMPLE_RATE,
                transform=transform,
                delete_cached_after_use=True,
                use_full_image=self.config.USE_FULL_IMAGE
            )
        else:
            # Fallback to original loader
            dataset = ActionClassificationLoader(
                label_dir=self.config.TRAIN_LABEL_DIR if train else self.config.VAL_LABEL_DIR,
                work_memory_length=self.config.WORK_MEMORY_LENGTH,
                work_memory_sample_rate=self.config.WORK_MEMORY_SAMPLE_RATE,
                transform=transform
            )
        
        return DataLoader(
            dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=train,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=(self.device.type == 'cuda'),
            drop_last=True if train else False,
            persistent_workers=(self.config.NUM_WORKERS > 0)
        )
    
    def _get_model_name(self) -> str:
        """Get model name for checkpoint paths"""
        if self.config.MODEL_TYPE == 'x3d':
            return f'x3d_{self.config.MODEL_SIZE.lower()}'
        elif self.config.MODEL_TYPE == 'i3d':
            return 'i3d'
        elif self.config.MODEL_TYPE == 'resnext':
            return f'resnext{self.config.MODEL_DEPTH}'
        elif self.config.MODEL_TYPE == 'vit':
            return 'vit_l14_336'
        else:
            return f'{self.config.MODEL_TYPE}_{self.config.MODEL_SIZE.lower()}'
    
    def _resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint"""
        logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        
        checkpoint = self.checkpoint_manager.load_checkpoint(checkpoint_path)
        if checkpoint is None:
            logger.error("Failed to load checkpoint, starting from scratch")
            return
        
        # Load model state
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("Loaded model state")
        
        # Load optimizer state
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logger.info("Loaded optimizer state")
        
        # Load training state
        self.start_epoch = checkpoint.get('epoch', 0) + 1
        self.best_val_accuracy = checkpoint.get('best_val_accuracy', 0.0)
        
        logger.info(f"Resuming from epoch {self.start_epoch}, best val accuracy: {self.best_val_accuracy:.4f}")
    
    def _save_checkpoint(self, epoch: int, val_accuracy: float, is_best: bool = False):
        """Save checkpoint to S3 and locally"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_accuracy': self.best_val_accuracy,
            'config': self._export_config()
        }
        
        s3_path = self.checkpoint_manager.save_checkpoint(
            checkpoint, self.model_name, epoch, is_best
        )
        
        if is_best:
            self.best_val_accuracy = val_accuracy
            logger.info(f"New best model saved: {s3_path}")
        else:
            logger.info(f"Checkpoint saved: {s3_path}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        num_batches = 0
        
        pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader), desc=f"Epoch {epoch}")
        for batch_idx, (frames, targets) in pbar:
            frames = frames.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            try:
                # Forward pass
                outputs = self.model(frames)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()
                
                # Collect predictions and targets
                predictions = torch.argmax(outputs, dim=1)
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                    
            except Exception as e:
                logger.error(f"Error in training batch {batch_idx}: {e}")
                continue
        
        avg_loss = total_loss / max(num_batches, 1)
        accuracy = accuracy_score(all_targets, all_predictions)
        
        return {'train_loss': avg_loss, 'train_accuracy': accuracy}
    
    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        """Validate for one epoch"""
        self.model.eval()
        
        # Aggregate BN stats for X3D before validation only
        if (self.config.MODEL_TYPE == 'x3d' and 
            hasattr(self.model, 'aggregate_bn_stats')):
            _ = self.model.aggregate_bn_stats()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(enumerate(self.val_loader), total=len(self.val_loader), desc=f"Val {epoch}")
            for batch_idx, (frames, targets) in pbar:
                frames = frames.to(self.device)
                targets = targets.to(self.device)
                
                try:
                    # Forward pass
                    outputs = self.model(frames)
                    loss = self.criterion(outputs, targets)
                    pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})
                    
                    # Collect predictions and targets
                    predictions = torch.argmax(outputs, dim=1)
                    all_predictions.extend(predictions.cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())
                    
                    total_loss += loss.item()
                    num_batches += 1
                    
                except Exception as e:
                    logger.error(f"Error in validation batch {batch_idx}: {e}")
                    continue
        
        avg_loss = total_loss / max(num_batches, 1)
        accuracy = accuracy_score(all_targets, all_predictions)
        
        # Generate classification report
        class_names = [self.config.ID_TO_ACTION[i] for i in range(self.config.NUM_CLASSES)]
        labels = list(range(self.config.NUM_CLASSES))
        report = classification_report(
            all_targets, all_predictions,
            labels=labels,
            target_names=class_names,
            zero_division=0,
            output_dict=True
        )
        
        return {
            'val_loss': avg_loss, 
            'val_accuracy': accuracy,
            'classification_report': report
        }
    
    def train(self, num_epochs: int) -> None:
        """Train the model"""
        logger.info(f"Starting training for {num_epochs} epochs from epoch {self.start_epoch}")
        
        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []
        
        for epoch in range(self.start_epoch, num_epochs):
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            
            # Train
            train_metrics = self.train_epoch(epoch)
            train_losses.append(train_metrics['train_loss'])
            train_accuracies.append(train_metrics['train_accuracy'])
            
            # Validate
            val_metrics = self.validate_epoch(epoch)
            val_losses.append(val_metrics['val_loss'])
            val_accuracies.append(val_metrics['val_accuracy'])

            logger.info(
                f"Epoch {epoch+1} - Train Loss: {train_metrics['train_loss']:.4f}, "
                f"Train Acc: {train_metrics['train_accuracy']:.4f}, "
                f"Val Loss: {val_metrics['val_loss']:.4f}, Val Acc: {val_metrics['val_accuracy']:.4f}"
            )

            # Save checkpoint, keep best by val accuracy
            is_best = val_metrics['val_accuracy'] > self.best_val_accuracy
            if is_best:
                self.best_val_accuracy = val_metrics['val_accuracy']
            self._save_checkpoint(epoch, val_metrics['val_accuracy'], is_best)
        
        logger.info("Training completed!")
        
        # Save training history (with validation data)
        self.save_training_history(train_losses, val_losses, train_accuracies, val_accuracies)
    
    def save_checkpoint(self, epoch: int, val_accuracy: float, is_best: bool = False) -> None:
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_accuracy': val_accuracy,
            'config': self._export_config()
        }
        
        filename = f"checkpoint_epoch_{epoch}.pt"
        if is_best:
            filename = "best_model.pt"
        
        torch.save(checkpoint, filename)
        logger.info(f"Checkpoint saved: {filename}")
    
    def save_training_history(self, train_losses: list, val_losses: list, 
                            train_accuracies: list, val_accuracies: list) -> None:
        """Save training history"""
        history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accuracies': train_accuracies,
            'val_accuracies': val_accuracies,
            'config': self._export_config()
        }
        
        with open('training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info("Training history saved to training_history.json")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Action Classification Model')
    parser.add_argument('--model', type=str, default='x3d', 
                       choices=['x3d', 'i3d', 'resnext', 'vit'],
                       help='Model type to train')
    parser.add_argument('--model_size', type=str, default='M', 
                       choices=['S', 'M', 'XL'],
                       help='Model size for X3D')
    parser.add_argument('--model_depth', type=int, default=50, 
                       choices=[50, 101],
                       help='Model depth for ResNeXt')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--data_path', type=str, default=None, help='Path to data')
    parser.add_argument('--resume_from', type=str, default=None, help='Resume from S3 checkpoint')
    parser.add_argument('--ssl_checkpoint_path', type=str, default=None, help='SSL checkpoint for ViT')
    parser.add_argument('--subset', type=str, default='full', 
                       choices=['tiny', 'small', 'medium', 'large', 'xlarge', 'full'],
                       help='Training subset size')
    parser.add_argument('--use_split_loader', action='store_true', default=True,
                       help='Use improved loader with split support')
    parser.add_argument('--use_full_image', action='store_true', default=False,
                       help='Use full-frame sampling instead of bbox crops')
    parser.add_argument('--freeze_backbone', action='store_true', default=False,
                       help='Freeze ViT backbone and only train classifier head')
    
    args = parser.parse_args()
    
    # Update config with command line arguments
    ClassificationConfig.MODEL_TYPE = args.model
    ClassificationConfig.MODEL_SIZE = args.model_size
    ClassificationConfig.MODEL_DEPTH = args.model_depth
    ClassificationConfig.BATCH_SIZE = args.batch_size
    ClassificationConfig.LEARNING_RATE = args.lr
    ClassificationConfig.EPOCHS = args.epochs
    ClassificationConfig.TRAIN_SUBSET = args.subset
    ClassificationConfig.USE_SPLIT_LOADER = args.use_split_loader
    ClassificationConfig.USE_FULL_IMAGE = args.use_full_image
    if args.data_path:
        ClassificationConfig.DATA_PATH = args.data_path
    if args.ssl_checkpoint_path:
        ClassificationConfig.VIT_SSL_CHECKPOINT = args.ssl_checkpoint_path
    if args.freeze_backbone:
        ClassificationConfig.VIT_FREEZE_BACKBONE = args.freeze_backbone
    
    # Create trainer
    trainer = ActionClassificationTrainer(
        ClassificationConfig,
        model_type=args.model,
        model_size=args.model_size,
        model_depth=args.model_depth,
        data_path=args.data_path,
        resume_from=args.resume_from,
        use_full_image=args.use_full_image
    )
    
    # Start training
    trainer.train(args.epochs)


if __name__ == "__main__":
    main()
