"""
Example Usage: Creating Publication-Quality Figures

This script demonstrates how to use the architecture analysis tools
to create figures suitable for papers, presentations, and documentation.

Run this after installing all dependencies:
    pip install -r requirements.txt
"""

import sys
import os

# Example 1: Quick Parameter Comparison
print("="*70)
print("EXAMPLE 1: Quick Parameter Comparison")
print("="*70)
print("\nRun the quick comparison script:")
print("  python quick_comparison.py")
print("\nThis will show you parameter counts and model sizes.")

# Example 2: Detailed Architecture Summary
print("\n\n" + "="*70)
print("EXAMPLE 2: Detailed Layer-by-Layer Summary")
print("="*70)
print("\nGenerate detailed summaries for all models:")
print("  python visualize_architectures.py --summary")
print("\nOutputs:")
print("  - outputs/i3d_summary.txt")
print("  - outputs/x3d_m_summary.txt")
print("  - outputs/resnext101_summary.txt")
print("\nUse these for understanding layer dimensions and bottlenecks.")

# Example 3: Computation Graphs
print("\n\n" + "="*70)
print("EXAMPLE 3: Computation Graphs for Papers")
print("="*70)
print("\nGenerate visual computation graphs:")
print("  python visualize_architectures.py --graphs")
print("\nOutputs:")
print("  - outputs/i3d.png")
print("  - outputs/x3d_m.png")
print("  - outputs/resnext101.png")
print("\nNote: Requires system graphviz installation")
print("      (sudo apt-get install graphviz)")

# Example 4: Interactive ONNX Visualization
print("\n\n" + "="*70)
print("EXAMPLE 4: Interactive Model Exploration")
print("="*70)
print("\nExport to ONNX and visualize interactively:")
print("  python visualize_architectures.py --export-onnx")
print("  netron outputs/x3d_m.onnx")
print("\nThis opens an interactive web interface where you can:")
print("  - Click on layers to see details")
print("  - Zoom and pan the architecture")
print("  - Export specific sections")

# Example 5: Complete Analysis
print("\n\n" + "="*70)
print("EXAMPLE 5: Complete Analysis for Documentation")
print("="*70)
print("\nGenerate everything at once:")
print("  python visualize_architectures.py --all")
print("\nThis creates:")
print("  - Comparison tables (CSV + Markdown)")
print("  - Detailed summaries")
print("  - Computation graphs")
print("  - ONNX models")

# Example 6: Custom Comparison Script
print("\n\n" + "="*70)
print("EXAMPLE 6: Custom Analysis Script")
print("="*70)
print("\nCreate your own analysis script:")

code_example = """
import torch
import sys
sys.path.insert(0, '../')
from models import create_model

# Create models
i3d = create_model('i3d', num_classes=4, pretrained_path=None)
x3d = create_model('x3d', num_classes=4, model_size='M', pretrained_path=None)

# Compare specific layers
print("I3D first conv:", i3d.backbone.Conv3d_1a_7x7)
print("X3D first conv:", x3d.backbone.stem)

# Test forward pass
dummy_input = torch.randn(1, 3, 16, 224, 224)
i3d_out = i3d(dummy_input)
x3d_out = x3d(dummy_input)

print(f"I3D output shape: {i3d_out.shape}")
print(f"X3D output shape: {x3d_out.shape}")
"""

print(code_example)

# Example 7: For LaTeX Tables
print("\n\n" + "="*70)
print("EXAMPLE 7: Generate LaTeX Table")
print("="*70)
print("\nAfter running comparison:")
print("  python visualize_architectures.py --comparison")
print("\nConvert CSV to LaTeX:")

latex_example = """
import pandas as pd

df = pd.read_csv('outputs/model_comparison.csv')
latex_table = df.to_latex(index=False, caption='Model Architecture Comparison')

with open('outputs/model_comparison.tex', 'w') as f:
    f.write(latex_table)
"""

print(latex_example)

# Example 8: Batch Processing
print("\n\n" + "="*70)
print("EXAMPLE 8: Batch Process All Models")
print("="*70)
print("\nCreate a script to process all model variants:")

batch_example = """
#!/bin/bash

# Generate analysis for all X3D variants
for size in S M XL; do
    echo "Analyzing X3D-${size}..."
    python -c "
import torch
import sys
sys.path.insert(0, '../')
from models import create_model

model = create_model('x3d', num_classes=4, model_size='${size}', pretrained_path=None)
params = sum(p.numel() for p in model.parameters())
print(f'X3D-${size}: {params:,} parameters')
" > outputs/x3d_${size}_params.txt
done
"""

print(batch_example)

# Final recommendations
print("\n\n" + "="*70)
print("RECOMMENDATIONS FOR DIFFERENT USE CASES")
print("="*70)

recommendations = {
    "Paper/Thesis": [
        "1. Generate comparison table: --comparison",
        "2. Export ONNX for architecture figures: --export-onnx",
        "3. Include parameter counts in methods section",
        "4. Use Netron screenshots for architecture diagrams"
    ],
    "Presentation/Slides": [
        "1. Run quick_comparison.py for overview",
        "2. Create simplified diagrams from ONNX exports",
        "3. Highlight key differences (params, FLOPs)",
        "4. Show sample outputs and shapes"
    ],
    "Code Documentation": [
        "1. Include detailed summaries: --summary",
        "2. Link to ONNX models for exploration",
        "3. Document layer names and dimensions",
        "4. Add comparison table to README"
    ],
    "Model Selection": [
        "1. Compare FLOPs and parameters: --comparison",
        "2. Check memory usage with detailed summaries",
        "3. Test inference speed on target hardware",
        "4. Consider X3D for edge, I3D for cloud"
    ]
}

for use_case, steps in recommendations.items():
    print(f"\n{use_case}:")
    for step in steps:
        print(f"  {step}")

print("\n" + "="*70)
print("Get started with: python quick_comparison.py")
print("="*70)


