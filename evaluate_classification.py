"""
Evaluation script for action classification
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json
import os
import cv2
import boto3
from datetime import datetime

from models import create_model
from action_classification_loader import ActionClassificationLoader
from config import ClassificationConfig
from checkpoint_utils import create_checkpoint_manager
from fixed_classification_loader import FixedActionClassificationLoader


def load_model_from_checkpoint(checkpoint_path: str, model_type: str, 
                              model_size: str = 'M', model_depth: int = 50,
                              num_classes: int = 9) -> nn.Module:
    """
    Load model from S3 or local checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint (S3 or local)
        model_type: Type of model ('x3d', 'i3d', 'resnext', 'vit')
        model_size: Model size for X3D
        model_depth: Model depth for ResNeXt
        num_classes: Number of classes
        
    Returns:
        Loaded model
    """
    # Create checkpoint manager
    checkpoint_manager = create_checkpoint_manager()
    
    # Load checkpoint
    checkpoint = checkpoint_manager.load_checkpoint(checkpoint_path)
    if checkpoint is None:
        raise ValueError(f"Failed to load checkpoint from {checkpoint_path}")
    
    # Create model with type-specific kwargs
    model_config = {'num_classes': num_classes}
    if model_type == 'x3d':
        model_config['model_size'] = model_size
    elif model_type == 'resnext':
        model_config['model_depth'] = model_depth
    elif model_type == 'vit':
        model_config.update({
            'ssl_checkpoint_path': checkpoint.get('config', {}).get('VIT_SSL_CHECKPOINT'),
            'model_name': 'ViT-L-14-336',
            'pretrained': 'openai'
        })
    # i3d and others: no extra args beyond num_classes
    model = create_model(model_type, **model_config)
    
    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model state from checkpoint")
    else:
        raise ValueError("No model state found in checkpoint")
    
    return model


def evaluate_model(model: nn.Module, data_loader: DataLoader, 
                  device: str = 'cuda') -> Dict:
    """
    Evaluate model on dataset
    
    Args:
        model: Trained model
        data_loader: Data loader for evaluation
        device: Device to run evaluation on
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch_idx, (frames, targets) in enumerate(data_loader):
            frames = frames.to(device)
            targets = targets.to(device)
            
            # Get predictions
            outputs = model(frames)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            # Store results
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            
            if batch_idx % 10 == 0:
                print(f"Processed batch {batch_idx}/{len(data_loader)}")
    
    # Calculate metrics
    accuracy = accuracy_score(all_targets, all_predictions)
    
    # Classification report
    class_names = [ClassificationConfig.ID_TO_ACTION[i] for i in range(ClassificationConfig.NUM_CLASSES)]
    report = classification_report(all_targets, all_predictions, 
                                target_names=class_names, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities
    }


def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def _s3_upload_file(bucket: str, prefix: str, local_path: str, key_name: str = None) -> str:
    if not os.path.exists(local_path):
        return ''
    s3 = boto3.client('s3')
    key = os.path.join(prefix.rstrip('/'), key_name or os.path.basename(local_path))
    s3.upload_file(local_path, bucket, key)
    return f"s3://{bucket}/{key}"

def _s3_upload_bytes(bucket: str, key: str, data: bytes) -> str:
    s3 = boto3.client('s3')
    import io
    bio = io.BytesIO(data)
    s3.upload_fileobj(bio, bucket, key)
    return f"s3://{bucket}/{key}"
def plot_training_curves(history_file: str = 'training_history.json'):
    """Plot training curves from history file"""
    with open(history_file, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    ax1.plot(epochs, history['train_losses'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['val_losses'], 'r-', label='Val Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy curves
    ax2.plot(epochs, history['train_accuracies'], 'b-', label='Train Accuracy')
    ax2.plot(epochs, history['val_accuracies'], 'r-', label='Val Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    # Per-class precision
    if 'per_class_precision' in history:
        class_names = list(history['per_class_precision'].keys())
        precisions = list(history['per_class_precision'].values())
        ax3.bar(class_names, precisions)
        ax3.set_title('Per-Class Precision')
        ax3.set_xlabel('Class')
        ax3.set_ylabel('Precision')
        ax3.tick_params(axis='x', rotation=45)
    
    # Per-class recall
    if 'per_class_recall' in history:
        class_names = list(history['per_class_recall'].keys())
        recalls = list(history['per_class_recall'].values())
        ax4.bar(class_names, recalls)
        ax4.set_title('Per-Class Recall')
        ax4.set_xlabel('Class')
        ax4.set_ylabel('Recall')
        ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()


class GradCAM:
    """Minimal Grad-CAM for 3D CNNs (uses last nn.Conv3d by default)."""
    def __init__(self, model: nn.Module, target_layer: nn.Module = None):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None
        self.handle_fwd = None
        self.handle_bwd = None
        self.target_layer = target_layer or self._find_last_conv3d(model)
        if self.target_layer is None:
            raise ValueError("No Conv3d layer found for Grad-CAM")
        self._register_hooks()

    def _find_last_conv3d(self, m: nn.Module):
        last = None
        for module in m.modules():
            if isinstance(module, nn.Conv3d):
                last = module
        return last

    def _register_hooks(self):
        def fw_hook(_, __, output):
            # clone to avoid view + inplace issues
            self.activations = output.detach().clone()
        def bw_hook(_, grad_in, grad_out):
            # clone to avoid view + inplace issues
            self.gradients = grad_out[0].detach().clone()
        self.handle_fwd = self.target_layer.register_forward_hook(fw_hook)
        self.handle_bwd = self.target_layer.register_full_backward_hook(bw_hook)

    def remove_hooks(self):
        if self.handle_fwd:
            self.handle_fwd.remove()
        if self.handle_bwd:
            self.handle_bwd.remove()

    def __call__(self, inputs: torch.Tensor, target_index: int = None) -> np.ndarray:
        """
        inputs: [B, T, C, H, W]
        Returns CAM heatmap per frame: [T, H, W] in [0,1]
        """
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(inputs)
        if target_index is None:
            target_index = int(outputs.argmax(dim=1).item())
        score = outputs[:, target_index].sum()
        score.backward()
        # activations: [B, C, T, H, W] or sometimes [B, C, D, H, W]
        A = self.activations  # [B, C, T, H, W]
        G = self.gradients    # same shape
        if A is None or G is None:
            raise RuntimeError("Grad-CAM hooks not invoked; target layer mismatch")
        weights = G.mean(dim=(2, 3, 4), keepdim=True)  # [B, C, 1, 1, 1]
        cam = (weights * A).sum(dim=1)  # [B, T, H, W]
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-6)
        cam_np = cam[0].detach().cpu().numpy()  # [T, H, W]
        return cam_np


def _denormalize(frames: torch.Tensor) -> np.ndarray:
    """frames: [T, C, H, W] normalized; return uint8 [T, H, W, C]"""
    mean = np.array(ClassificationConfig.MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(ClassificationConfig.STD, dtype=np.float32).reshape(1, 3, 1, 1)
    x = frames.detach().cpu().numpy()
    x = (x * std + mean)
    x = (x.transpose(0, 2, 3, 1) * 255.0).clip(0, 255).astype(np.uint8)
    return x


def _overlay_cam_on_frames(
    frames_thwc: np.ndarray,
    cam_thw: np.ndarray,
    heat_alpha: float = 0.7,
    img_alpha: float = 0.3,
    gamma: float = 1.0
) -> List[np.ndarray]:
    out = []
    T = min(frames_thwc.shape[0], cam_thw.shape[0])
    for t in range(T):
        img = frames_thwc[t]
        h, w = img.shape[:2]
        cam = cam_thw[t]
        if gamma is not None and abs(gamma - 1.0) > 1e-6:
            cam = np.power(cam, gamma)
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-6)
        cam = cv2.resize(cam, (w, h))
        heat = (cam * 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, img_alpha, heat, heat_alpha, 0)
        out.append(overlay)
    return out


def _set_inplace_activations(module: nn.Module, inplace: bool = False) -> None:
    for m in module.modules():
        if isinstance(m, (nn.ReLU, nn.LeakyReLU, nn.SiLU)) and hasattr(m, 'inplace'):
            m.inplace = inplace


def generate_gradcam_visuals(
    model: nn.Module,
    device: torch.device,
    samples: int = 3,
    out_dir: str = './cam_outputs',
    use_predicted: bool = True,
    upload_to_s3: bool = False,
    s3_bucket: str = '',
    s3_prefix: str = '',
    timestamp: str = ''
):
    if not upload_to_s3:
        os.makedirs(out_dir, exist_ok=True)
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(ClassificationConfig.FRAME_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=ClassificationConfig.MEAN, std=ClassificationConfig.STD),
    ])
    dataset = FixedActionClassificationLoader(
        split='val',
        subset='full',
        work_memory_length=ClassificationConfig.WORK_MEMORY_LENGTH,
        work_memory_sample_rate=ClassificationConfig.WORK_MEMORY_SAMPLE_RATE,
        transform=transform,
        delete_cached_after_use=False,
        use_full_image=ClassificationConfig.USE_FULL_IMAGE
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=ClassificationConfig.NUM_WORKERS, pin_memory=(device.type=='cuda'))

    # Disable in-place activations to avoid view+inplace autograd conflicts during CAM
    _set_inplace_activations(model, inplace=False)
    cam = GradCAM(model)
    count = 0
    for (frames, targets) in loader:
        if samples >= 0 and count >= samples:
            break
        # frames: [1, T, C, H, W]
        frames = frames.to(device)
        model.zero_grad(set_to_none=True)
        # First pass without grads to choose target class
        with torch.no_grad():
            outputs = model(frames)
            preds = outputs.argmax(dim=1)
            target_idx = preds.item() if use_predicted else targets.item()

        # Second pass with gradients enabled for Grad-CAM
        for p in model.parameters():
            p.requires_grad_(True)
        frames_gc = frames.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            cam_map = cam(frames_gc, target_index=target_idx)  # [T,H,W]

        # Visualize
        frames_cpu = frames[0].detach().cpu()  # [T,C,H,W]
        frames_img = _denormalize(frames_cpu)
        overlays = _overlay_cam_on_frames(frames_img, cam_map, heat_alpha=0.8, img_alpha=0.2, gamma=0.7)
        grid = np.concatenate(overlays[:min(8, len(overlays))], axis=1)
        png_ok, png_buf = cv2.imencode('.png', cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        if not png_ok:
            print("Warning: failed to encode CAM image")
        else:
            if upload_to_s3:
                cams_key = os.path.join(s3_prefix.rstrip('/'), timestamp, 'cams', f'cam_sample_{count}.png')
                s3_uri = _s3_upload_bytes(s3_bucket, cams_key, png_buf.tobytes())
                print(f"Uploaded CAM: {s3_uri} (class {target_idx})")
            else:
                out_path = os.path.join(out_dir, f"cam_sample_{count}.png")
                with open(out_path, 'wb') as f:
                    f.write(png_buf.tobytes())
                print(f"Saved CAM: {out_path} (class {target_idx})")
        count += 1
    cam.remove_hooks()

def analyze_predictions(model: nn.Module, data_loader: DataLoader, 
                       device: str = 'cuda', num_samples: int = 5):
    """
    Analyze predictions on sample data
    
    Args:
        model: Trained model
        data_loader: Data loader
        device: Device to run on
        num_samples: Number of samples to analyze
    """
    model.eval()
    
    with torch.no_grad():
        for i, (frames, targets) in enumerate(data_loader):
            if i >= num_samples:
                break
                
            frames = frames.to(device)
            targets = targets.to(device)
            
            # Get predictions
            outputs = model(frames)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            print(f"\nSample {i+1}:")
            print(f"Input shape: {frames.shape}")
            print(f"Target shape: {targets.shape}")
            print(f"Prediction shape: {outputs.shape}")
            
            # Analyze each sample in the batch
            for j in range(min(3, frames.shape[0])):  # Show first 3 samples
                target_class = ClassificationConfig.ID_TO_ACTION[targets[j].item()]
                pred_class = ClassificationConfig.ID_TO_ACTION[predictions[j].item()]
                confidence = probabilities[j][predictions[j]].item()
                
                print(f"  Sample {j+1}:")
                print(f"    Ground truth: {target_class}")
                print(f"    Prediction: {pred_class}")
                print(f"    Confidence: {confidence:.3f}")
                
                # Show top 3 predictions
                top3_probs, top3_indices = torch.topk(probabilities[j], 3)
                print(f"    Top 3 predictions:")
                for k in range(3):
                    class_name = ClassificationConfig.ID_TO_ACTION[top3_indices[k].item()]
                    prob = top3_probs[k].item()
                    print(f"      {k+1}. {class_name}: {prob:.3f}")


def main():
    """Main evaluation function"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model_config = ClassificationConfig.get_model_config()
    model = create_model(ClassificationConfig.MODEL_TYPE, **model_config)
    model = model.to(device)
    
    # Load checkpoint if available
    checkpoint_path = 'best_model.pt'
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    except FileNotFoundError:
        print("No checkpoint found, using random weights")
    
    # Create data loader
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(ClassificationConfig.FRAME_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=ClassificationConfig.MEAN, std=ClassificationConfig.STD),
    ])
    
    # Use fixed loader with split support (consistent with training)
    dataset = FixedActionClassificationLoader(
        split='val',
        subset='full',  # Always use full validation set
        work_memory_length=ClassificationConfig.WORK_MEMORY_LENGTH,
        work_memory_sample_rate=ClassificationConfig.WORK_MEMORY_SAMPLE_RATE,
        transform=transform,
        delete_cached_after_use=False
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=ClassificationConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=ClassificationConfig.NUM_WORKERS,
        pin_memory=True
    )
    
    print(f"Evaluating on {len(dataset)} samples")
    
    # Evaluate model
    metrics = evaluate_model(model, data_loader, device)
    # Save metrics to JSON for later analysis / S3 upload
    try:
        cm_list = np.asarray(metrics['confusion_matrix']).tolist()
        to_save = {
            'accuracy': float(metrics['accuracy']),
            'classification_report': metrics['classification_report'],
            'confusion_matrix': cm_list,
            'num_samples': len(metrics.get('targets', [])),
        }
        with open('evaluation_metrics.json', 'w') as f:
            json.dump(to_save, f, indent=2)
        print("Saved metrics to evaluation_metrics.json")
    except Exception as e:
        print(f"Warning: failed to save evaluation_metrics.json: {e}")

    # Generate and save confusion matrix image
    try:
        class_names = [ClassificationConfig.ID_TO_ACTION[i] for i in range(ClassificationConfig.NUM_CLASSES)]
        plot_confusion_matrix(metrics['confusion_matrix'], class_names, save_path='confusion_matrix.png')
        print("Saved confusion_matrix.png")
    except Exception as e:
        print(f"Warning: failed to save confusion_matrix.png: {e}")

    # Optionally generate training curves if history is present
    try:
        if os.path.exists('training_history.json'):
            plot_training_curves('training_history.json')
            print("Saved training_curves.png")
    except Exception as e:
        print(f"Warning: failed to save training_curves.png: {e}")
    
    print("\nEvaluation Results:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    
    print("\nPer-Class Metrics:")
    class_names = [ClassificationConfig.ID_TO_ACTION[i] for i in range(ClassificationConfig.NUM_CLASSES)]
    for class_name in class_names:
        if class_name in metrics['classification_report']:
            report = metrics['classification_report'][class_name]
            print(f"  {class_name}:")
            print(f"    Precision: {report['precision']:.4f}")
            print(f"    Recall: {report['recall']:.4f}")
            print(f"    F1-Score: {report['f1-score']:.4f}")
    
    # Plot confusion matrix
    plot_confusion_matrix(metrics['confusion_matrix'], class_names)
    
    # Analyze sample predictions
    print("\nAnalyzing sample predictions...")
    analyze_predictions(model, data_loader, device, num_samples=3)
    
    # Plot training curves if available
    try:
        plot_training_curves()
    except FileNotFoundError:
        print("No training history found")


def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Action Classification Model')
    parser.add_argument('--model', type=str, required=True,
                       choices=['x3d', 'i3d', 'resnext', 'vit'],
                       help='Model type')
    parser.add_argument('--model_size', type=str, default='M',
                       choices=['S', 'M', 'XL'],
                       help='Model size for X3D')
    parser.add_argument('--model_depth', type=int, default=50,
                       choices=[50, 101],
                       help='Model depth for ResNeXt')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint (S3 or local)')
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to data')
    parser.add_argument('--num_classes', type=int, default=ClassificationConfig.NUM_CLASSES,
                       help='Number of classes (default from ClassificationConfig)')
    parser.add_argument('--enable_cam', action='store_true', help='Generate Grad-CAM visualizations')
    parser.add_argument('--cam_samples', type=int, default=3, help='Number of samples for CAM')
    parser.add_argument('--cam_output_dir', type=str, default='./cam_outputs', help='Directory to save CAM outputs')
    parser.add_argument('--cam_use_predicted', action='store_true', help='Use predicted class for CAM (default: target)')
    parser.add_argument('--upload_to_s3', action='store_true', help='Upload outputs to S3')
    parser.add_argument('--s3_bucket', type=str, default='veesion-data-analyses', help='S3 bucket for uploads')
    parser.add_argument('--s3_prefix', type=str, default='sandbox/mohammed/eval_outputs', help='S3 prefix for uploads')
    parser.add_argument('--use_full_image', action='store_true', default=False,
                       help='Use full-frame sampling instead of bbox crops')
    
    args = parser.parse_args()
    
    # Update config
    if args.data_path:
        ClassificationConfig.DATA_PATH = args.data_path
    ClassificationConfig.USE_FULL_IMAGE = args.use_full_image
    
    # Load model from checkpoint
    model = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        model_type=args.model,
        model_size=args.model_size,
        model_depth=args.model_depth,
        num_classes=args.num_classes
    )
    
    # Move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    print(f"Loaded {args.model} model from {args.checkpoint}")
    print(f"Using device: {device}")

    # Build validation DataLoader (full val split)
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(ClassificationConfig.FRAME_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=ClassificationConfig.MEAN, std=ClassificationConfig.STD),
    ])
    dataset = FixedActionClassificationLoader(
        split='val',
        subset='full',
        work_memory_length=ClassificationConfig.WORK_MEMORY_LENGTH,
        work_memory_sample_rate=ClassificationConfig.WORK_MEMORY_SAMPLE_RATE,
        transform=transform,
        delete_cached_after_use=False,
        use_full_image=ClassificationConfig.USE_FULL_IMAGE
    )
    data_loader = DataLoader(
        dataset,
        batch_size=ClassificationConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=ClassificationConfig.NUM_WORKERS,
        pin_memory=True
    )
    

    # Evaluate over full validation set
    metrics = evaluate_model(model, data_loader, device)

    # Save metrics locally
    try:
        cm_list = np.asarray(metrics['confusion_matrix']).tolist()
        to_save = {
            'accuracy': float(metrics['accuracy']),
            'classification_report': metrics['classification_report'],
            'confusion_matrix': cm_list,
            'num_samples': len(metrics.get('targets', [])),
        }
        with open('evaluation_metrics.json', 'w') as f:
            json.dump(to_save, f, indent=2)
        print("Saved metrics to evaluation_metrics.json")
    except Exception as e:
        print(f"Warning: failed to save evaluation_metrics.json: {e}")

    # Save plots
    try:
        class_names = [ClassificationConfig.ID_TO_ACTION[i] for i in range(ClassificationConfig.NUM_CLASSES)]
        plot_confusion_matrix(metrics['confusion_matrix'], class_names, save_path='confusion_matrix.png')
        print("Saved confusion_matrix.png")
    except Exception as e:
        print(f"Warning: failed to save confusion_matrix.png: {e}")
    try:
        if os.path.exists('training_history.json'):
            plot_training_curves('training_history.json')
            print("Saved training_curves.png")
    except Exception as e:
        print(f"Warning: failed to save training_curves.png: {e}")

    # Upload metrics/plots first (if enabled)
    ts = None
    if args.upload_to_s3:
        ts = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
        base_prefix = os.path.join(args.s3_prefix.rstrip('/'), ts)
        cm_s3 = _s3_upload_file(args.s3_bucket, base_prefix, 'confusion_matrix.png')
        curves_s3 = _s3_upload_file(args.s3_bucket, base_prefix, 'training_curves.png')
        metrics_s3 = _s3_upload_file(args.s3_bucket, base_prefix, 'evaluation_metrics.json')
        print("Uploaded metrics to S3:")
        if cm_s3:
            print(" -", cm_s3)
        if curves_s3:
            print(" -", curves_s3)
        if metrics_s3:
            print(" -", metrics_s3)

    # Then CAMs (optional)
    if args.enable_cam:
        try:
            generate_gradcam_visuals(
                model=model,
                device=device,
                samples=args.cam_samples,
                out_dir=args.cam_output_dir,
                use_predicted=args.cam_use_predicted,
                upload_to_s3=args.upload_to_s3,
                s3_bucket=args.s3_bucket,
                s3_prefix=args.s3_prefix,
                timestamp=ts or ''
            )
        except Exception as e:
            print(f"Warning: CAM generation failed: {e}")


if __name__ == "__main__":
    main()

