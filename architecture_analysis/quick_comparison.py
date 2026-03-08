"""
Quick Model Comparison Script

Minimal dependencies version - only requires torch and pandas
Perfect for quick parameter and architecture comparisons
"""

import torch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import create_model


def count_parameters(model):
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model_info(model_name, model_type, **kwargs):
    """Get basic model information"""
    print(f"\nAnalyzing {model_name}...", end=" ")
    
    try:
        # Create model without pretrained weights
        kwargs['pretrained_path'] = None
        model = create_model(model_type, num_classes=4, **kwargs)
        model.eval()
        
        # Count parameters
        total_params, trainable_params = count_parameters(model)
        size_mb = total_params * 4 / (1024 ** 2)
        
        # Try a forward pass to check it works
        dummy_input = torch.randn(1, 3, 16, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
        
        info = {
            'Model': model_name,
            'Type': model_type.upper(),
            'Total Params': f"{total_params:,}",
            'Trainable': f"{trainable_params:,}",
            'Size (MB)': f"{size_mb:.2f}",
            'Output Shape': str(tuple(output.shape)),
        }
        
        print("✓")
        del model
        return info
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return None


def main():
    print("="*70)
    print(" " * 15 + "ACTION CLASSIFICATION MODEL COMPARISON")
    print("="*70)
    
    # Model configurations to compare
    models = [
        ("I3D", "i3d", {}),
        ("X3D-S", "x3d", {"model_size": "S"}),
        ("X3D-M", "x3d", {"model_size": "M"}),
        ("X3D-XL", "x3d", {"model_size": "XL"}),
        ("ResNeXt-50", "resnext", {"model_depth": 50}),
        ("ResNeXt-101", "resnext", {"model_depth": 101}),
    ]
    
    results = []
    for model_name, model_type, kwargs in models:
        info = get_model_info(model_name, model_type, **kwargs)
        if info:
            results.append(info)
    
    # Display results
    if results:
        print("\n" + "="*70)
        print("COMPARISON RESULTS")
        print("="*70 + "\n")
        
        try:
            import pandas as pd
            df = pd.DataFrame(results)
            print(df.to_string(index=False))
            
            # Save to CSV
            output_path = 'outputs/quick_comparison.csv'
            df.to_csv(output_path, index=False)
            print(f"\n✓ Results saved to: {output_path}")
            
        except ImportError:
            # Fallback to simple print
            for result in results:
                print(f"\n{result['Model']}")
                print("-" * len(result['Model']))
                for key, value in result.items():
                    if key != 'Model':
                        print(f"  {key:20s}: {value}")
    
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
✓ I3D: Largest model, highest accuracy potential
✓ X3D: Most efficient family (S < M < XL)
✓ ResNeXt: Strong baseline with residual connections

For detailed analysis, run:
  python visualize_architectures.py --all
""")


if __name__ == '__main__':
    main()


