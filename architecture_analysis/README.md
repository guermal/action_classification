# Architecture Analysis Tool

This directory contains tools for visualizing and comparing the architectures of action classification models (I3D, X3D, ResNeXt-101).

## Quick Start

```bash
# Navigate to this directory
cd action_detection/action_classification/architecture_analysis

# Install dependencies
pip install -r requirements.txt

# Run basic comparison
python visualize_architectures.py

# Run all analyses
python visualize_architectures.py --all
```

## Features

### 1. **Architecture Overview** 
High-level conceptual comparison of model designs.

```bash
python visualize_architectures.py --overview
```

Output: Console text describing each architecture's key features.

### 2. **Model Comparison Table**
Quantitative comparison of parameters, size, and FLOPs.

```bash
python visualize_architectures.py --comparison
```

Outputs:
- `outputs/model_comparison.csv` - Spreadsheet format
- `outputs/model_comparison.md` - Markdown table

### 3. **Detailed Layer Summaries**
Layer-by-layer breakdown with shapes and parameter counts.

```bash
python visualize_architectures.py --summary
```

Outputs:
- `outputs/i3d_summary.txt`
- `outputs/x3d_m_summary.txt`
- `outputs/resnext101_summary.txt`

### 4. **Computation Graphs**
Visual flowcharts of the forward pass (requires graphviz).

```bash
python visualize_architectures.py --graphs
```

Outputs:
- `outputs/i3d.png`
- `outputs/x3d_m.png`
- `outputs/resnext101.png`

**Note:** Requires system graphviz installation:
```bash
# Ubuntu/Debian
sudo apt-get install graphviz

# macOS
brew install graphviz
```

### 5. **ONNX Export**
Export models to ONNX format for interactive visualization.

```bash
python visualize_architectures.py --export-onnx
```

Outputs:
- `outputs/i3d.onnx`
- `outputs/x3d_m.onnx`
- `outputs/resnext101.onnx`

View with [Netron](https://github.com/lutzroeder/netron):
```bash
pip install netron
netron outputs/i3d.onnx
```

## Complete Analysis

Run all analyses at once:

```bash
python visualize_architectures.py --all --output-dir ./my_analysis
```

## Output Structure

```
outputs/
├── model_comparison.csv          # Comparison table (CSV)
├── model_comparison.md           # Comparison table (Markdown)
├── i3d_summary.txt              # I3D detailed summary
├── x3d_m_summary.txt            # X3D-M detailed summary
├── resnext101_summary.txt       # ResNeXt-101 detailed summary
├── i3d.png                      # I3D computation graph
├── x3d_m.png                    # X3D-M computation graph
├── resnext101.png               # ResNeXt-101 computation graph
├── i3d.onnx                     # I3D ONNX model
├── x3d_m.onnx                   # X3D-M ONNX model
└── resnext101.onnx              # ResNeXt-101 ONNX model
```

## Dependencies

### Required
- `torch` - PyTorch framework
- `pandas` - Table formatting
- `torchinfo` - Layer-by-layer summaries

### Optional
- `torchviz` - Computation graphs (also requires system graphviz)
- `fvcore` - FLOPs calculation
- `onnx` - ONNX export
- `netron` - Interactive ONNX visualization

Install all:
```bash
pip install -r requirements.txt
```

## Architecture Comparison Summary

| Model | Parameters | FLOPs | Key Advantage |
|-------|-----------|-------|---------------|
| **I3D** | ~12M | High | Accurate temporal modeling |
| **X3D-M** | ~3.8M | Low | Efficient, mobile-friendly |
| **ResNeXt-101** | ~8M (pruned) | Medium | Strong baseline, good transfer |

### When to Use Each Model

- **I3D**: When accuracy is paramount and computational resources are available
- **X3D**: For deployment on edge devices or when efficiency matters
- **ResNeXt-101**: Good general-purpose choice with pre-trained weights

## Customization

### Add New Models

Edit `visualize_architectures.py` and add to `models_config`:

```python
models_config = [
    ('I3D', 'i3d', {}),
    ('Your Model', 'your_model_type', {'param': value}),
    # ...
]
```

### Change Input Size

Modify the `input_size` variable:

```python
input_size = (1, 3, 32, 256, 256)  # (B, C, T, H, W)
```

## Troubleshooting

### "No module named 'torchviz'"
```bash
pip install torchviz
```

### "failed to execute ['dot', '-Tpng']"
Install system graphviz:
```bash
sudo apt-get install graphviz  # Ubuntu
brew install graphviz          # macOS
```

### "RuntimeError: CUDA out of memory"
Models are created in eval mode without pretrained weights to save memory. If still running out:
```python
# Reduce batch size in input_size
input_size = (1, 3, 8, 112, 112)  # Smaller dimensions
```

### "fvcore not found"
FLOPs calculation is optional:
```bash
pip install fvcore  # Or skip FLOPs in output
```

## Examples

### For a Paper/Presentation

```bash
# Generate all visualizations
python visualize_architectures.py --all

# Use the outputs:
# - Include model_comparison.md table in paper
# - Use computation graphs in architecture figures
# - Reference parameter counts from CSV
```

### For Code Documentation

```bash
# Generate summaries only
python visualize_architectures.py --summary

# Copy relevant sections from *_summary.txt to your docs
```

### For Interactive Exploration

```bash
# Export to ONNX and open in browser
python visualize_architectures.py --export-onnx
netron outputs/x3d_m.onnx
```

## Additional Resources

- [I3D Paper](https://arxiv.org/abs/1705.07750) - Quo Vadis, Action Recognition?
- [X3D Paper](https://arxiv.org/abs/2004.04730) - X3D: Expanding Architectures for Efficient Video Recognition
- [ResNeXt Paper](https://arxiv.org/abs/1611.05431) - Aggregated Residual Transformations
- [Netron](https://github.com/lutzroeder/netron) - Neural network visualizer

## License

Part of the Action Detection project.


