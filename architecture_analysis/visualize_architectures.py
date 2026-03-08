"""
Architecture Visualization and Comparison Tool for Action Classification Models

This script generates comprehensive visualizations and comparisons of I3D, X3D, and ResNeXt-101
architectures used in the action classification project.

Requirements:
    pip install torchviz torchinfo graphviz fvcore pandas
    
Usage:
    python visualize_architectures.py --all
    python visualize_architectures.py --summary
    python visualize_architectures.py --graphs
    python visualize_architectures.py --export-onnx
"""

import torch
import sys
import os
import argparse
from pathlib import Path

# Add parent directory to path to import models
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import create_model


def print_section_header(title):
    """Print formatted section header"""
    print("\n" + "="*80)
    print(f"{title:^80}")
    print("="*80 + "\n")


def get_model_summary_stats(model_name, model, input_size=(1, 3, 16, 224, 224)):
    """Get comprehensive statistics about a model"""
    print(f"Analyzing {model_name}...")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Calculate model size in MB
    size_mb = total_params * 4 / (1024 ** 2)  # float32 = 4 bytes
    
    stats = {
        'Model': model_name,
        'Total Parameters': f"{total_params:,}",
        'Trainable Parameters': f"{trainable_params:,}",
        'Size (MB)': f"{size_mb:.2f}",
    }
    
    # Try to get FLOPS (optional, requires fvcore)
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy_input = torch.randn(*input_size)
        flops = FlopCountAnalysis(model, dummy_input)
        gflops = flops.total() / 1e9
        stats['GFLOPs'] = f"{gflops:.2f}"
    except ImportError:
        stats['GFLOPs'] = 'N/A (install fvcore)'
    except Exception as e:
        stats['GFLOPs'] = f'Error: {str(e)[:20]}'
    
    return stats


def compare_models_table(output_dir='./outputs'):
    """Generate comparison table of all models"""
    print_section_header("Model Comparison Table")
    
    models_config = [
        ('I3D', 'i3d', {}),
        ('X3D-S', 'x3d', {'model_size': 'S'}),
        ('X3D-M', 'x3d', {'model_size': 'M'}),
        ('X3D-XL', 'x3d', {'model_size': 'XL'}),
        ('ResNeXt-50', 'resnext', {'model_depth': 50}),
        ('ResNeXt-101', 'resnext', {'model_depth': 101}),
    ]
    
    stats_list = []
    for model_name, model_type, kwargs in models_config:
        try:
            # Don't load pretrained weights for architecture analysis
            kwargs_copy = kwargs.copy()
            kwargs_copy['pretrained_path'] = None
            model = create_model(model_type, num_classes=4, **kwargs_copy)
            model.eval()
            stats = get_model_summary_stats(model_name, model)
            stats_list.append(stats)
            del model  # Free memory
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"Error with {model_name}: {e}")
            continue
    
    # Create comparison table
    try:
        import pandas as pd
        df = pd.DataFrame(stats_list)
        print(df.to_string(index=False))
        
        # Save to CSV
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, 'model_comparison.csv')
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Saved comparison table to: {csv_path}")
        
        # Save as markdown table
        md_path = os.path.join(output_dir, 'model_comparison.md')
        with open(md_path, 'w') as f:
            f.write("# Model Architecture Comparison\n\n")
            f.write(df.to_markdown(index=False))
        print(f"✓ Saved markdown table to: {md_path}")
        
    except ImportError:
        print("Install pandas for better table formatting: pip install pandas")
        for stats in stats_list:
            print(stats)


def generate_detailed_summary(output_dir='./outputs'):
    """Generate detailed layer-by-layer summary using torchinfo"""
    try:
        from torchinfo import summary
    except ImportError:
        print("Install torchinfo for detailed summaries: pip install torchinfo")
        return
    
    print_section_header("Detailed Architecture Summaries")
    
    models_config = [
        ('I3D', 'i3d', {}),
        ('X3D-M', 'x3d', {'model_size': 'M'}),
        ('ResNeXt-101', 'resnext', {'model_depth': 101}),
    ]
    
    input_size = (1, 3, 16, 224, 224)  # (B, C, T, H, W)
    os.makedirs(output_dir, exist_ok=True)
    
    for model_name, model_type, kwargs in models_config:
        print(f"\n{'='*80}")
        print(f"{model_name} Architecture Details")
        print(f"{'='*80}\n")
        
        try:
            kwargs_copy = kwargs.copy()
            kwargs_copy['pretrained_path'] = None
            model = create_model(model_type, num_classes=4, **kwargs_copy)
            model.eval()
            
            # Generate summary
            summary_str = str(summary(
                model, 
                input_size=input_size,
                col_names=["input_size", "output_size", "num_params", "kernel_size"],
                depth=4,
                verbose=0
            ))
            
            print(summary_str)
            
            # Save to file
            output_file = os.path.join(output_dir, f'{model_name.lower().replace("-", "_")}_summary.txt')
            with open(output_file, 'w') as f:
                f.write(f"{model_name} Architecture Summary\n")
                f.write("="*80 + "\n\n")
                f.write(summary_str)
            print(f"\n✓ Saved detailed summary to: {output_file}")
            
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"Error generating summary for {model_name}: {e}")


def generate_computation_graphs(output_dir='./outputs'):
    """Generate computation graphs using torchviz"""
    try:
        from torchviz import make_dot
    except ImportError:
        print("Install torchviz and graphviz for graph generation:")
        print("  pip install torchviz")
        print("  Also install graphviz system package")
        return
    
    print_section_header("Generating Computation Graphs")
    
    models_config = [
        ('i3d', 'i3d', {}),
        ('x3d_m', 'x3d', {'model_size': 'M'}),
        ('resnext101', 'resnext', {'model_depth': 101}),
    ]
    
    dummy_input = torch.randn(1, 3, 16, 224, 224)
    os.makedirs(output_dir, exist_ok=True)
    
    for filename, model_type, kwargs in models_config:
        print(f"Generating graph for {filename}...")
        try:
            kwargs_copy = kwargs.copy()
            kwargs_copy['pretrained_path'] = None
            model = create_model(model_type, num_classes=4, **kwargs_copy)
            model.eval()
            
            # Forward pass
            output = model(dummy_input)
            
            # Generate graph
            graph = make_dot(output, params=dict(model.named_parameters()))
            graph_path = os.path.join(output_dir, filename)
            graph.render(graph_path, format='png', cleanup=True)
            
            print(f"✓ Saved computation graph to: {graph_path}.png")
            
            del model, output
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"✗ Error generating graph for {filename}: {e}")


def export_onnx_models(output_dir='./outputs'):
    """Export models to ONNX format for visualization in Netron"""
    print_section_header("Exporting Models to ONNX")
    
    models_config = [
        ('i3d', 'i3d', {}),
        ('x3d_m', 'x3d', {'model_size': 'M'}),
        ('resnext101', 'resnext', {'model_depth': 101}),
    ]
    
    dummy_input = torch.randn(1, 3, 16, 224, 224)
    os.makedirs(output_dir, exist_ok=True)
    
    for filename, model_type, kwargs in models_config:
        print(f"Exporting {filename} to ONNX...")
        try:
            kwargs_copy = kwargs.copy()
            kwargs_copy['pretrained_path'] = None
            model = create_model(model_type, num_classes=4, **kwargs_copy)
            model.eval()
            
            onnx_path = os.path.join(output_dir, f'{filename}.onnx')
            torch.onnx.export(
                model, 
                dummy_input, 
                onnx_path,
                input_names=['video_input'],
                output_names=['class_logits'],
                dynamic_axes={
                    'video_input': {0: 'batch_size'},
                    'class_logits': {0: 'batch_size'}
                },
                opset_version=11
            )
            
            print(f"✓ Saved ONNX model to: {onnx_path}")
            print(f"  View with: netron {onnx_path}")
            
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"✗ Error exporting {filename}: {e}")


def print_architecture_overview():
    """Print high-level architecture overview"""
    print_section_header("Architecture Overview")
    
    architectures = {
        'I3D (Inflated 3D ConvNet)': {
            'Type': '3D CNN with Inception modules',
            'Key Innovation': 'Inflated 2D ImageNet weights to 3D',
            'Temporal Processing': '3D convolutions throughout',
            'Notable Features': [
                '- Mixed convolution kernel sizes (1x1, 3x3, 5x5)',
                '- Concatenated outputs from parallel paths',
                '- Two-stream architecture (RGB + Flow)',
                '- Good for fine temporal details'
            ],
            'Typical Params': '~12M per stream',
            'Input Shape': '(B, 3, T, 224, 224)',
            'Best For': 'High accuracy, complex temporal patterns'
        },
        'X3D (Efficient Video Network)': {
            'Type': 'Efficient 3D CNN',
            'Key Innovation': 'Progressive expansion in multiple axes',
            'Temporal Processing': 'Depthwise separable 3D convolutions',
            'Notable Features': [
                '- Channel expansion (from 2D to 3D)',
                '- Spatial expansion (progressive resolution)',
                '- Temporal expansion (frame rate adaptation)',
                '- Squeeze-and-Excitation blocks',
                '- Mobile-optimized design'
            ],
            'Typical Params': 'S: 3.8M, M: 3.8M, XL: 11M',
            'Input Shape': '(B, 3, T, 224, 224)',
            'Best For': 'Efficiency, mobile deployment'
        },
        'ResNeXt-101': {
            'Type': '3D Residual Network with grouped convolutions',
            'Key Innovation': 'Grouped convolutions (cardinality)',
            'Temporal Processing': 'Uniform 3D kernels with residual connections',
            'Notable Features': [
                '- 101 layers with skip connections',
                '- Grouped convolutions (32 groups)',
                '- Bottleneck architecture (1x1 -> 3x3 -> 1x1)',
                '- Temporal downsampling at each stage',
                '- Pruned version available (~8M params)'
            ],
            'Typical Params': '~44M (full), ~8M (pruned)',
            'Input Shape': '(B, 3, T, 112, 112)',
            'Best For': 'Strong baselines, transfer learning'
        }
    }
    
    for model_name, details in architectures.items():
        print(f"\n{model_name}")
        print("-" * len(model_name))
        for key, value in details.items():
            if isinstance(value, list):
                print(f"\n{key}:")
                for item in value:
                    print(f"  {item}")
            else:
                print(f"{key}: {value}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description='Visualize and compare action classification model architectures'
    )
    parser.add_argument('--all', action='store_true', 
                       help='Run all analysis methods')
    parser.add_argument('--overview', action='store_true',
                       help='Print high-level architecture overview')
    parser.add_argument('--comparison', action='store_true',
                       help='Generate comparison table')
    parser.add_argument('--summary', action='store_true',
                       help='Generate detailed layer summaries')
    parser.add_argument('--graphs', action='store_true',
                       help='Generate computation graphs (requires graphviz)')
    parser.add_argument('--export-onnx', action='store_true',
                       help='Export models to ONNX format')
    parser.add_argument('--output-dir', type=str, default='./outputs',
                       help='Output directory for generated files')
    
    args = parser.parse_args()
    
    # If no specific option selected, show overview and comparison
    if not any([args.all, args.overview, args.comparison, args.summary, 
                args.graphs, args.export_onnx]):
        args.overview = True
        args.comparison = True
    
    # Create output directory
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    print_section_header("Architecture Analysis Tool")
    print(f"Output directory: {output_dir}\n")
    
    # Run selected analyses
    if args.all or args.overview:
        print_architecture_overview()
    
    if args.all or args.comparison:
        compare_models_table(output_dir)
    
    if args.all or args.summary:
        generate_detailed_summary(output_dir)
    
    if args.all or args.graphs:
        generate_computation_graphs(output_dir)
    
    if args.all or args.export_onnx:
        export_onnx_models(output_dir)
    
    print_section_header("Analysis Complete")
    print(f"All outputs saved to: {output_dir}")
    print("\nNext steps:")
    print("  - Review the comparison table: model_comparison.csv")
    print("  - View ONNX models with: netron <model>.onnx")
    print("  - Check detailed summaries in *_summary.txt files")


if __name__ == '__main__':
    main()


