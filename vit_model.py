"""
ViT model for action classification using SSL-trained ViT backbone
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any
import os
import open_clip
from open_clip import create_model_and_transforms


class ViTClassifier(nn.Module):
    """ViT model for action classification using SSL-trained backbone"""
    
    def __init__(self, num_classes: int = 9, 
                 ssl_checkpoint_path: Optional[str] = None,
                 model_name: str = "ViT-L-14-336",
                 pretrained: str = "openai",
                 dropout: float = 0.5,
                 freeze_backbone: bool = False):
        super(ViTClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_name = model_name
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        
        # Create the base ViT model
        model, _, _ = create_model_and_transforms(
            model_name=model_name,
            pretrained=pretrained,
            precision="fp32",
            device="cpu",  # Will move to proper device later
        )
        
        # Extract the visual backbone
        self.backbone = model.visual
        
        # Load SSL-trained weights if provided
        if ssl_checkpoint_path:
            print(f"Loading SSL-trained ViT weights from {ssl_checkpoint_path}")
            
            # Handle S3 paths like other models
            if ssl_checkpoint_path.startswith('s3://'):
                from s3_utils import get_local_model_path
                local_path = get_local_model_path(ssl_checkpoint_path)
                if local_path and os.path.exists(local_path):
                    ssl_checkpoint_path = local_path
                else:
                    print("Failed to download from S3, using pretrained weights only")
                    ssl_checkpoint_path = None
            
            if ssl_checkpoint_path and os.path.exists(ssl_checkpoint_path):
                checkpoint = torch.load(ssl_checkpoint_path, map_location='cpu')
                
                if 'visual' in checkpoint:
                    # Load the SSL-trained visual backbone
                    self.backbone.load_state_dict(checkpoint['visual'], strict=True)
                    print("Successfully loaded SSL-trained visual backbone")
                else:
                    print("No 'visual' key found in checkpoint, using pretrained weights")
            else:
                print(f"SSL checkpoint not found, using pretrained weights only")
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone frozen")
        else:
            print("Backbone trainable")
        
        # Get the output dimension of the backbone
        backbone_dim = self.backbone.output_dim
        
        # Create classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(backbone_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        # Initialize classifier weights
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def replace_logits(self, num_classes: int):
        """Replace the final classification layer"""
        self.classifier[-1] = nn.Linear(self.classifier[-1].in_features, num_classes)
        self.num_classes = num_classes
        
        # Reinitialize the new layer
        nn.init.trunc_normal_(self.classifier[-1].weight, std=0.02)
        if self.classifier[-1].bias is not None:
            nn.init.zeros_(self.classifier[-1].bias)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (B, T, C, H, W) or (B, C, T, H, W)
            
        Returns:
            Classification logits (B, num_classes)
        """
        batch_size = x.shape[0]
        
        # Handle different input formats
        if len(x.shape) == 5:
            if x.shape[1] == 3:  # (B, C, T, H, W)
                # Reshape to (B*T, C, H, W) for frame-wise processing
                x = x.permute(0, 2, 1, 3, 4)  # (B, T, C, H, W)
            # Now x is (B, T, C, H, W)
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)  # (B*T, C, H, W)
        else:
            raise ValueError(f"Expected input shape (B, T, C, H, W) or (B, C, T, H, W), got {x.shape}")
        
        # Process each frame through the ViT backbone
        # ViT expects (B*T, C, H, W)
        features = self.backbone(x)  # (B*T, backbone_dim)
        
        # Reshape back to (B, T, backbone_dim)
        features = features.view(batch_size, -1, features.shape[-1])  # (B, T, backbone_dim)
        
        # Global average pooling over time dimension
        features = features.mean(dim=1)  # (B, backbone_dim)
        
        # Classification head
        logits = self.classifier(features)  # (B, num_classes)
        
        return logits
    
    def get_features(self, x):
        """
        Get intermediate features without classification
        
        Args:
            x: Input tensor (B, T, C, H, W) or (B, C, T, H, W)
            
        Returns:
            Features (B, backbone_dim)
        """
        batch_size = x.shape[0]
        
        # Handle different input formats
        if len(x.shape) == 5:
            if x.shape[1] == 3:  # (B, C, T, H, W)
                x = x.permute(0, 2, 1, 3, 4)  # (B, T, C, H, W)
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)  # (B*T, C, H, W)
        else:
            raise ValueError(f"Expected input shape (B, T, C, H, W) or (B, C, T, H, W), got {x.shape}")
        
        # Process through backbone
        features = self.backbone(x)  # (B*T, backbone_dim)
        features = features.view(batch_size, -1, features.shape[-1])  # (B, T, backbone_dim)
        features = features.mean(dim=1)  # (B, backbone_dim)
        
        return features


def create_vit_classifier(num_classes: int = 9, 
                         ssl_checkpoint_path: Optional[str] = None,
                         model_name: str = "ViT-L-14-336",
                         pretrained: str = "openai",
                         dropout: float = 0.5,
                         freeze_backbone: bool = False) -> ViTClassifier:
    """
    Factory function to create ViT classifier
    
    Args:
        num_classes: Number of output classes
        ssl_checkpoint_path: Path to SSL-trained checkpoint
        model_name: ViT model name
        pretrained: Pretrained weights to use if no SSL checkpoint
        dropout: Dropout rate
        freeze_backbone: Whether to freeze the backbone
        
    Returns:
        ViTClassifier instance
    """
    return ViTClassifier(
        num_classes=num_classes,
        ssl_checkpoint_path=ssl_checkpoint_path,
        model_name=model_name,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone
    )
