"""
Unified model classes for action classification
"""
import torch
import torch.nn as nn
from typing import Optional, Dict, Any
import os

# Import model implementations
from x3d_model import generate_model as generate_x3d_model
from pytorch_i3d import InceptionI3d
from resnext_pruned import ResNeXt, ResNeXtBottleneck
from vit_model import ViTClassifier
from s3_utils import get_local_model_path


class X3DClassifier(nn.Module):
    """X3D model for action classification"""
    
    def __init__(self, num_classes: int = 9, model_size: str = 'M', 
                 pretrained_path: Optional[str] = None, dropout: float = 0.5):
        super(X3DClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_size = model_size
        
        # Generate X3D model
        self.backbone = generate_x3d_model(
            x3d_version=model_size,
            n_classes=400,  # Kinetics-400 pretrained
            n_input_channels=3,
            dropout=dropout,
            base_bn_splits=1,
            task='class'  # Use 'class' for classification
        )
        
        # Load pretrained weights if available
        if pretrained_path:
            print(f"Loading X3D pretrained weights from {pretrained_path}")
            if pretrained_path.startswith('s3://'):
                # Download from S3 if needed
                local_path = get_local_model_path(pretrained_path)
                if local_path and os.path.exists(local_path):
                    pretrained_path = local_path
                else:
                    print("Failed to download from S3, using random initialization")
                    pretrained_path = None
            
            if pretrained_path and os.path.exists(pretrained_path):
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                if 'model_state_dict' in checkpoint:
                    self.backbone.load_state_dict(checkpoint['model_state_dict'], strict=False)
                else:
                    self.backbone.load_state_dict(checkpoint, strict=False)
                print(f"Successfully loaded pretrained weights from {pretrained_path}")
            else:
                print(f"Pretrained weights not found, using random initialization")
        
        # Replace final layer for our number of classes
        self.backbone.replace_logits(num_classes)
    
    def replace_logits(self, num_classes: int):
        """Replace the final classification layer"""
        self.backbone.replace_logits(num_classes)
        self.num_classes = num_classes
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, T, H, W)
            
        Returns:
            Classification logits (B, num_classes)
        """
        # X3D expects (B, C, T, H, W)
        if len(x.shape) == 5 and x.shape[1] == 3:
            # Already in correct format
            pass
        elif len(x.shape) == 5:
            # Assume (B, T, C, H, W) -> (B, C, T, H, W)
            x = x.permute(0, 2, 1, 3, 4)
        else:
            raise ValueError(f"Expected input shape (B, C, T, H, W) or (B, T, C, H, W), got {x.shape}")
        
        # Forward through X3D
        output = self.backbone(x)
        
        # X3D returns (B, num_classes, 1), squeeze the last dimension
        if len(output.shape) == 3:
            output = output.squeeze(-1)
        
        return output
    
    def aggregate_bn_stats(self):
        """Aggregate batch normalization statistics for evaluation (X3D only)"""
        if hasattr(self.backbone, 'aggregate_sub_bn_stats'):
            return self.backbone.aggregate_sub_bn_stats()
        return 0


class I3DClassifier(nn.Module):
    """I3D model for action classification"""
    
    def __init__(self, num_classes: int = 9, pretrained_path: Optional[str] = None, 
                 dropout: float = 0.5):
        super(I3DClassifier, self).__init__()
        
        self.num_classes = num_classes
        
        # Create I3D model
        self.backbone = InceptionI3d(
            num_classes=400,  # Kinetics-400 pretrained
            in_channels=3,
            dropout_keep_prob=1.0 - dropout
        )
        
        # Load pretrained weights if available
        if pretrained_path:
            print(f"Loading I3D pretrained weights from {pretrained_path}")
            if pretrained_path.startswith('s3://'):
                # Download from S3 if needed
                local_path = get_local_model_path(pretrained_path)
                if local_path and os.path.exists(local_path):
                    pretrained_path = local_path
                else:
                    print("Failed to download from S3, using random initialization")
                    pretrained_path = None
            
            if pretrained_path and os.path.exists(pretrained_path):
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                if 'model_state_dict' in checkpoint:
                    self.backbone.load_state_dict(checkpoint['model_state_dict'], strict=False)
                else:
                    self.backbone.load_state_dict(checkpoint, strict=False)
                print(f"Successfully loaded pretrained weights from {pretrained_path}")
            else:
                print(f"Pretrained weights not found, using random initialization")
        
        # Replace final layer for our number of classes
        self.backbone.replace_logits(num_classes)
    
    def replace_logits(self, num_classes: int):
        """Replace the final classification layer"""
        self.backbone.replace_logits(num_classes)
        self.num_classes = num_classes
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, T, H, W)
            
        Returns:
            Classification logits (B, num_classes)
        """
        # I3D expects (B, C, T, H, W)
        if len(x.shape) == 5 and x.shape[1] == 3:
            # Already in correct format
            pass
        elif len(x.shape) == 5:
            # Assume (B, T, C, H, W) -> (B, C, T, H, W)
            x = x.permute(0, 2, 1, 3, 4)
        else:
            raise ValueError(f"Expected input shape (B, C, T, H, W) or (B, T, C, H, W), got {x.shape}")
        
        # Forward through I3D
        output = self.backbone(x)
        
        # I3D returns (B, num_classes), no need to squeeze
        return output


class ResNeXtClassifier(nn.Module):
    """ResNeXt model for action classification"""
    
    def __init__(self, num_classes: int = 9, model_depth: int = 50, 
                 pretrained_path: Optional[str] = None, dropout: float = 0.5):
        super(ResNeXtClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_depth = model_depth
        
        # Get pruning parameters for the model depth
        pruning_parameters = self._get_pruning_parameters(model_depth)
        
        # Create ResNeXt model
        if model_depth == 50:
            self.backbone = ResNeXt(
                block=ResNeXtBottleneck,
                layers=[3, 4, 6, 3],
                shortcut_type='B',
                cardinality=32,
                sample_size=112,
                sample_duration=16,
                num_classes=400,  # Kinetics-400 pretrained
                pruning_parameters=pruning_parameters
            )
        elif model_depth == 101:
            self.backbone = ResNeXt(
                block=ResNeXtBottleneck,
                layers=[3, 4, 23, 3],
                shortcut_type='B',
                cardinality=32,
                sample_size=112,
                sample_duration=16,
                num_classes=400,  # Kinetics-400 pretrained
                pruning_parameters=pruning_parameters
            )
        else:
            raise ValueError(f"Unsupported ResNeXt depth: {model_depth}")
        
        # Load pretrained weights if available
        if pretrained_path:
            print(f"Loading ResNeXt pretrained weights from {pretrained_path}")
            if pretrained_path.startswith('s3://'):
                # Download from S3 if needed
                local_path = get_local_model_path(pretrained_path)
                if local_path and os.path.exists(local_path):
                    pretrained_path = local_path
                else:
                    print("Failed to download from S3, using random initialization")
                    pretrained_path = None
            
            if pretrained_path and os.path.exists(pretrained_path):
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                if 'model_state_dict' in checkpoint:
                    self.backbone.load_state_dict(checkpoint['model_state_dict'], strict=False)
                else:
                    self.backbone.load_state_dict(checkpoint, strict=False)
                print(f"Successfully loaded pretrained weights from {pretrained_path}")
            else:
                print(f"Pretrained weights not found, using random initialization")
        
        # Replace final layer for our number of classes
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
    
    def _get_pruning_parameters(self, model_depth: int) -> dict:
        """Get pruning parameters for ResNeXt models"""
        if model_depth == 50:
            return self._get_resnext50_pruning_parameters()
        elif model_depth == 101:
            return self._get_resnext101_pruning_parameters()
        else:
            raise ValueError(f"Unsupported ResNeXt depth: {model_depth}")
    
    def _get_resnext50_pruning_parameters(self) -> dict:
        """Get pruning parameters for ResNeXt-50"""
        return {
            # Initial conv layer
            'conv1': [64, 3],
            'bn1': [64],
            
            # Layer 1
            'layer1.0.conv1': [64, 64],
            'layer1.0.bn1': [64],
            'layer1.0.conv2': [64, 64],
            'layer1.0.bn2': [64],
            'layer1.0.conv3': [128, 64],
            'layer1.0.bn3': [128],
            'layer1.0.downsample.0': [128, 64],
            'layer1.0.downsample.1': [128],
            
            'layer1.1.conv1': [64, 128],
            'layer1.1.bn1': [64],
            'layer1.1.conv2': [64, 64],
            'layer1.1.bn2': [64],
            'layer1.1.conv3': [128, 64],
            'layer1.1.bn3': [128],
            
            'layer1.2.conv1': [64, 128],
            'layer1.2.bn1': [64],
            'layer1.2.conv2': [64, 64],
            'layer1.2.bn2': [64],
            'layer1.2.conv3': [128, 64],
            'layer1.2.bn3': [128],
            
            # Layer 2
            'layer2.0.conv1': [128, 128],
            'layer2.0.bn1': [128],
            'layer2.0.conv2': [128, 128],
            'layer2.0.bn2': [128],
            'layer2.0.conv3': [256, 128],
            'layer2.0.bn3': [256],
            'layer2.0.downsample.0': [256, 128],
            'layer2.0.downsample.1': [256],
            
            'layer2.1.conv1': [128, 256],
            'layer2.1.bn1': [128],
            'layer2.1.conv2': [128, 128],
            'layer2.1.bn2': [128],
            'layer2.1.conv3': [256, 128],
            'layer2.1.bn3': [256],
            
            'layer2.2.conv1': [128, 256],
            'layer2.2.bn1': [128],
            'layer2.2.conv2': [128, 128],
            'layer2.2.bn2': [128],
            'layer2.2.conv3': [256, 128],
            'layer2.2.bn3': [256],
            
            'layer2.3.conv1': [128, 256],
            'layer2.3.bn1': [128],
            'layer2.3.conv2': [128, 128],
            'layer2.3.bn2': [128],
            'layer2.3.conv3': [256, 128],
            'layer2.3.bn3': [256],
            
            # Layer 3
            'layer3.0.conv1': [256, 256],
            'layer3.0.bn1': [256],
            'layer3.0.conv2': [256, 256],
            'layer3.0.bn2': [256],
            'layer3.0.conv3': [512, 256],
            'layer3.0.bn3': [512],
            'layer3.0.downsample.0': [512, 256],
            'layer3.0.downsample.1': [512],
            
            'layer3.1.conv1': [256, 512],
            'layer3.1.bn1': [256],
            'layer3.1.conv2': [256, 256],
            'layer3.1.bn2': [256],
            'layer3.1.conv3': [512, 256],
            'layer3.1.bn3': [512],
            
            'layer3.2.conv1': [256, 512],
            'layer3.2.bn1': [256],
            'layer3.2.conv2': [256, 256],
            'layer3.2.bn2': [256],
            'layer3.2.conv3': [512, 256],
            'layer3.2.bn3': [512],
            
            'layer3.3.conv1': [256, 512],
            'layer3.3.bn1': [256],
            'layer3.3.conv2': [256, 256],
            'layer3.3.bn2': [256],
            'layer3.3.conv3': [512, 256],
            'layer3.3.bn3': [512],
            
            'layer3.4.conv1': [256, 512],
            'layer3.4.bn1': [256],
            'layer3.4.conv2': [256, 256],
            'layer3.4.bn2': [256],
            'layer3.4.conv3': [512, 256],
            'layer3.4.bn3': [512],
            
            'layer3.5.conv1': [256, 512],
            'layer3.5.bn1': [256],
            'layer3.5.conv2': [256, 256],
            'layer3.5.bn2': [256],
            'layer3.5.conv3': [512, 256],
            'layer3.5.bn3': [512],
            
            # Layer 4
            'layer4.0.conv1': [512, 512],
            'layer4.0.bn1': [512],
            'layer4.0.conv2': [512, 512],
            'layer4.0.bn2': [512],
            'layer4.0.conv3': [1024, 512],
            'layer4.0.bn3': [1024],
            'layer4.0.downsample.0': [1024, 512],
            'layer4.0.downsample.1': [1024],
            
            'layer4.1.conv1': [512, 1024],
            'layer4.1.bn1': [512],
            'layer4.1.conv2': [512, 512],
            'layer4.1.bn2': [512],
            'layer4.1.conv3': [1024, 512],
            'layer4.1.bn3': [1024],
            
            'layer4.2.conv1': [512, 1024],
            'layer4.2.bn1': [512],
            'layer4.2.conv2': [512, 512],
            'layer4.2.bn2': [512],
            'layer4.2.conv3': [1024, 512],
            'layer4.2.bn3': [1024],
            
            # Final layer
            'fc': [400, 1024]
        }
    
    def _get_resnext101_pruning_parameters(self) -> dict:
        """Get pruning parameters for ResNeXt-101 (pruned version)"""
        return {
            # Initial conv layer
            'conv1': [56, 3],
            'bn1': [56],
            
            # Layer 1
            'layer1.0.conv1': [32, 56],
            'layer1.0.bn1': [32],
            'layer1.0.conv2': [64, 1],
            'layer1.0.bn2': [64],
            'layer1.0.conv3': [256, 64],
            'layer1.0.bn3': [256],
            'layer1.0.downsample.0': [256, 56],
            'layer1.0.downsample.1': [256],
            
            'layer1.1.conv1': [32, 256],
            'layer1.1.bn1': [32],
            'layer1.1.conv2': [64, 1],
            'layer1.1.bn2': [64],
            'layer1.1.conv3': [256, 64],
            'layer1.1.bn3': [256],
            
            'layer1.2.conv1': [32, 256],
            'layer1.2.bn1': [32],
            'layer1.2.conv2': [64, 1],
            'layer1.2.bn2': [64],
            'layer1.2.conv3': [256, 64],
            'layer1.2.bn3': [256],
            
            # Layer 2
            'layer2.0.conv1': [160, 256],
            'layer2.0.bn1': [160],
            'layer2.0.conv2': [160, 5],
            'layer2.0.bn2': [160],
            'layer2.0.conv3': [508, 160],
            'layer2.0.bn3': [508],
            'layer2.0.downsample.0': [508, 256],
            'layer2.0.downsample.1': [508],
            
            'layer2.1.conv1': [32, 508],
            'layer2.1.bn1': [32],
            'layer2.1.conv2': [64, 1],
            'layer2.1.bn2': [64],
            'layer2.1.conv3': [508, 64],
            'layer2.1.bn3': [508],
            
            'layer2.2.conv1': [96, 508],
            'layer2.2.bn1': [96],
            'layer2.2.conv2': [96, 3],
            'layer2.2.bn2': [96],
            'layer2.2.conv3': [508, 96],
            'layer2.2.bn3': [508],
            
            'layer2.3.conv1': [96, 508],
            'layer2.3.bn1': [96],
            'layer2.3.conv2': [96, 3],
            'layer2.3.bn2': [96],
            'layer2.3.conv3': [508, 96],
            'layer2.3.bn3': [508],
            
            # Layer 3 (23 blocks for ResNeXt-101)
            'layer3.0.conv1': [192, 508],
            'layer3.0.bn1': [192],
            'layer3.0.conv2': [224, 6],
            'layer3.0.bn2': [224],
            'layer3.0.conv3': [1021, 224],
            'layer3.0.bn3': [1021],
            'layer3.0.downsample.0': [1021, 508],
            'layer3.0.downsample.1': [1021],
            
            'layer3.1.conv1': [32, 1021],
            'layer3.1.bn1': [32],
            'layer3.1.conv2': [32, 1],
            'layer3.1.bn2': [32],
            'layer3.1.conv3': [1021, 32],
            'layer3.1.bn3': [1021],
            
            'layer3.2.conv1': [32, 1021],
            'layer3.2.bn1': [32],
            'layer3.2.conv2': [32, 1],
            'layer3.2.bn2': [32],
            'layer3.2.conv3': [1021, 32],
            'layer3.2.bn3': [1021],
            
            'layer3.3.conv1': [32, 1021],
            'layer3.3.bn1': [32],
            'layer3.3.conv2': [32, 1],
            'layer3.3.bn2': [32],
            'layer3.3.conv3': [1021, 32],
            'layer3.3.bn3': [1021],
            
            'layer3.4.conv1': [32, 1021],
            'layer3.4.bn1': [32],
            'layer3.4.conv2': [32, 1],
            'layer3.4.bn2': [32],
            'layer3.4.conv3': [1021, 32],
            'layer3.4.bn3': [1021],
            
            'layer3.5.conv1': [32, 1021],
            'layer3.5.bn1': [32],
            'layer3.5.conv2': [32, 1],
            'layer3.5.bn2': [32],
            'layer3.5.conv3': [1021, 32],
            'layer3.5.bn3': [1021],
            
            'layer3.6.conv1': [32, 1021],
            'layer3.6.bn1': [32],
            'layer3.6.conv2': [32, 1],
            'layer3.6.bn2': [32],
            'layer3.6.conv3': [1021, 32],
            'layer3.6.bn3': [1021],
            
            'layer3.7.conv1': [32, 1021],
            'layer3.7.bn1': [32],
            'layer3.7.conv2': [32, 1],
            'layer3.7.bn2': [32],
            'layer3.7.conv3': [1021, 32],
            'layer3.7.bn3': [1021],
            
            'layer3.8.conv1': [64, 1021],
            'layer3.8.bn1': [64],
            'layer3.8.conv2': [64, 2],
            'layer3.8.bn2': [64],
            'layer3.8.conv3': [1021, 64],
            'layer3.8.bn3': [1021],
            
            'layer3.9.conv1': [32, 1021],
            'layer3.9.bn1': [32],
            'layer3.9.conv2': [32, 1],
            'layer3.9.bn2': [32],
            'layer3.9.conv3': [1021, 32],
            'layer3.9.bn3': [1021],
            
            'layer3.10.conv1': [64, 1021],
            'layer3.10.bn1': [64],
            'layer3.10.conv2': [64, 2],
            'layer3.10.bn2': [64],
            'layer3.10.conv3': [1021, 64],
            'layer3.10.bn3': [1021],
            
            'layer3.11.conv1': [32, 1021],
            'layer3.11.bn1': [32],
            'layer3.11.conv2': [64, 1],
            'layer3.11.bn2': [64],
            'layer3.11.conv3': [1021, 64],
            'layer3.11.bn3': [1021],
            
            'layer3.12.conv1': [32, 1021],
            'layer3.12.bn1': [32],
            'layer3.12.conv2': [32, 1],
            'layer3.12.bn2': [32],
            'layer3.12.conv3': [1021, 32],
            'layer3.12.bn3': [1021],
            
            'layer3.13.conv1': [64, 1021],
            'layer3.13.bn1': [64],
            'layer3.13.conv2': [64, 2],
            'layer3.13.bn2': [64],
            'layer3.13.conv3': [1021, 64],
            'layer3.13.bn3': [1021],
            
            'layer3.14.conv1': [32, 1021],
            'layer3.14.bn1': [32],
            'layer3.14.conv2': [32, 1],
            'layer3.14.bn2': [32],
            'layer3.14.conv3': [1021, 32],
            'layer3.14.bn3': [1021],
            
            'layer3.15.conv1': [32, 1021],
            'layer3.15.bn1': [32],
            'layer3.15.conv2': [32, 1],
            'layer3.15.bn2': [32],
            'layer3.15.conv3': [1021, 32],
            'layer3.15.bn3': [1021],
            
            'layer3.16.conv1': [64, 1021],
            'layer3.16.bn1': [64],
            'layer3.16.conv2': [64, 2],
            'layer3.16.bn2': [64],
            'layer3.16.conv3': [1021, 64],
            'layer3.16.bn3': [1021],
            
            'layer3.17.conv1': [32, 1021],
            'layer3.17.bn1': [32],
            'layer3.17.conv2': [32, 1],
            'layer3.17.bn2': [32],
            'layer3.17.conv3': [1021, 32],
            'layer3.17.bn3': [1021],
            
            'layer3.18.conv1': [64, 1021],
            'layer3.18.bn1': [64],
            'layer3.18.conv2': [64, 2],
            'layer3.18.bn2': [64],
            'layer3.18.conv3': [1021, 64],
            'layer3.18.bn3': [1021],
            
            'layer3.19.conv1': [64, 1021],
            'layer3.19.bn1': [64],
            'layer3.19.conv2': [64, 2],
            'layer3.19.bn2': [64],
            'layer3.19.conv3': [1021, 64],
            'layer3.19.bn3': [1021],
            
            'layer3.20.conv1': [32, 1021],
            'layer3.20.bn1': [32],
            'layer3.20.conv2': [32, 1],
            'layer3.20.bn2': [32],
            'layer3.20.conv3': [1021, 32],
            'layer3.20.bn3': [1021],
            
            'layer3.21.conv1': [32, 1021],
            'layer3.21.bn1': [32],
            'layer3.21.conv2': [32, 1],
            'layer3.21.bn2': [32],
            'layer3.21.conv3': [1021, 32],
            'layer3.21.bn3': [1021],
            
            'layer3.22.conv1': [64, 1021],
            'layer3.22.bn1': [64],
            'layer3.22.conv2': [64, 2],
            'layer3.22.bn2': [64],
            'layer3.22.conv3': [1021, 64],
            'layer3.22.bn3': [1021],
            
            # Layer 4
            'layer4.0.conv1': [96, 1021],
            'layer4.0.bn1': [96],
            'layer4.0.conv2': [96, 3],
            'layer4.0.bn2': [96],
            'layer4.0.conv3': [539, 96],
            'layer4.0.bn3': [539],
            'layer4.0.downsample.0': [539, 1021],
            'layer4.0.downsample.1': [539],
            
            'layer4.1.conv1': [96, 539],
            'layer4.1.bn1': [96],
            'layer4.1.conv2': [96, 3],
            'layer4.1.bn2': [96],
            'layer4.1.conv3': [539, 96],
            'layer4.1.bn3': [539],
            
            'layer4.2.conv1': [96, 539],
            'layer4.2.bn1': [96],
            'layer4.2.conv2': [96, 3],
            'layer4.2.bn2': [96],
            'layer4.2.conv3': [539, 96],
            'layer4.2.bn3': [539],
            
            # Final layer
            'fc': [24, 539]
        }
    
    def replace_logits(self, num_classes: int):
        """Replace the final classification layer"""
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.num_classes = num_classes
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, C, T, H, W)
            
        Returns:
            Classification logits (B, num_classes)
        """
        # ResNeXt expects (B, C, T, H, W)
        if len(x.shape) == 5 and x.shape[1] == 3:
            # Already in correct format
            pass
        elif len(x.shape) == 5:
            # Assume (B, T, C, H, W) -> (B, C, T, H, W)
            x = x.permute(0, 2, 1, 3, 4)
        else:
            raise ValueError(f"Expected input shape (B, C, T, H, W) or (B, T, C, H, W), got {x.shape}")
        
        # Forward through ResNeXt
        output = self.backbone(x)
        
        return output


class ViTClassifierWrapper(nn.Module):
    """Wrapper for ViTClassifier to match the interface of other models"""
    
    def __init__(self, num_classes: int = 9, ssl_checkpoint_path: Optional[str] = None,
                 model_name: str = "ViT-L-14-336", pretrained: str = "openai",
                 dropout: float = 0.5, freeze_backbone: bool = False):
        super(ViTClassifierWrapper, self).__init__()
        
        self.num_classes = num_classes
        self.vit_classifier = ViTClassifier(
            num_classes=num_classes,
            ssl_checkpoint_path=ssl_checkpoint_path,
            model_name=model_name,
            pretrained=pretrained,
            dropout=dropout,
            freeze_backbone=freeze_backbone
        )
    
    def replace_logits(self, num_classes: int):
        """Replace the final classification layer"""
        self.vit_classifier.replace_logits(num_classes)
        self.num_classes = num_classes
        
    def forward(self, x):
        """Forward pass"""
        return self.vit_classifier(x)
    
    def get_features(self, x):
        """Get intermediate features"""
        return self.vit_classifier.get_features(x)


def create_model(model_type: str, num_classes: int = 9, **kwargs) -> nn.Module:
    """
    Factory function to create models
    
    Args:
        model_type: Type of model ('x3d', 'i3d', 'resnext', 'vit')
        num_classes: Number of output classes
        **kwargs: Additional model-specific arguments
        
    Returns:
        Model instance
    """
    model_type = model_type.lower()
    
    if model_type == 'x3d':
        return X3DClassifier(num_classes=num_classes, **kwargs)
    elif model_type == 'i3d':
        return I3DClassifier(num_classes=num_classes, **kwargs)
    elif model_type == 'resnext':
        return ResNeXtClassifier(num_classes=num_classes, **kwargs)
    elif model_type == 'vit':
        return ViTClassifierWrapper(num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unsupported model type: {model_type}. Choose from 'x3d', 'i3d', 'resnext', 'vit'")


# Model configurations
MODEL_CONFIGS = {
    'x3d_s': {'model_type': 'x3d', 'model_size': 'S'},
    'x3d_m': {'model_type': 'x3d', 'model_size': 'M'},
    'x3d_xl': {'model_type': 'x3d', 'model_size': 'XL'},
    'i3d': {'model_type': 'i3d'},
    'resnext50': {'model_type': 'resnext', 'model_depth': 50},
    'resnext101': {'model_type': 'resnext', 'model_depth': 101},
    'vit_l14_336': {'model_type': 'vit', 'model_name': 'ViT-L-14-336', 'pretrained': 'openai'},
    'vit_l14_336_ssl': {'model_type': 'vit', 'model_name': 'ViT-L-14-336', 'pretrained': 'openai', 'ssl_checkpoint_path': '/home/ec2-user/ssl_training/outputs/simclr_vitl14_336/checkpoints/last.pt'},
}