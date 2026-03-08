"""
Generate concise PDF comparing models against baseline/dumb predictors
Using medium subset results
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

# Load results from the numbered files
with open('resnext101_results/evaluation_metrics (5).json', 'r') as f:
    resnext_results = json.load(f)

with open('x3d_results/evaluation_metrics (4).json', 'r') as f:
    x3d_results = json.load(f)

with open('subsets/bbox/subset_stats_train.json', 'r') as f:
    stats = json.load(f)

# Get class distribution from MEDIUM subset (not full)
class_dist = stats['medium']['class_ratios']
class_names = list(class_dist.keys())

# Calculate baselines
majority_acc = max(class_dist.values())
majority_class = max(class_dist, key=class_dist.get)
random_uniform_acc = 1 / len(class_dist)
stratified_acc = sum(p**2 for p in class_dist.values())

# Baseline F1 scores
majority_macro_f1 = (2 * majority_acc * majority_acc) / (majority_acc + majority_acc) / len(class_dist)
majority_weighted_f1 = class_dist[majority_class] * (2 * majority_acc * majority_acc) / (majority_acc + majority_acc)
stratified_macro_f1 = sum(class_dist.values()) / len(class_dist)
stratified_weighted_f1 = stratified_acc

# Create PDF
pdf_filename = 'baseline_comparison_medium.pdf'
with PdfPages(pdf_filename) as pdf:
    
    # Page 1: Main Comparison Table
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Model Performance vs Baseline Predictors (Medium Subset)', 
                 fontsize=18, fontweight='bold', y=0.96)
    
    # Dataset info
    ax_info = fig.add_axes([0.1, 0.85, 0.8, 0.08])
    ax_info.axis('off')
    info_text = f"Dataset: {resnext_results['num_samples']:,} test samples | 4 classes | Training on Medium subset (2,788 samples)"
    ax_info.text(0.5, 0.5, info_text, ha='center', va='center', fontsize=11, 
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    
    # Main comparison table
    ax = fig.add_axes([0.05, 0.25, 0.9, 0.55])
    ax.axis('tight')
    ax.axis('off')
    
    table_data = [
        ['Model', 'Accuracy', 'Macro F1', 'Weighted F1', 'Description'],
        ['', '', '', '', ''],
        ['Majority Class\n(Always predict "Dissim_sac")',
         f"{majority_acc:.2%}",
         f"{majority_macro_f1:.2%}",
         f"{majority_weighted_f1:.2%}",
         'Predicts most frequent class\nfor every sample'],
        ['Random Uniform\n(1/num_classes)',
         f"{random_uniform_acc:.2%}",
         '25.00%',
         '25.00%',
         'Predicts each class with\nequal probability (25%)'],
        ['Stratified Random\n(Weighted by distribution)',
         f"{stratified_acc:.2%}",
         f"{stratified_macro_f1:.2%}",
         f"{stratified_weighted_f1:.2%}",
         'Predicts randomly weighted\nby class frequencies'],
        ['', '', '', '', ''],
        ['ResNeXt-101',
         f"{resnext_results['accuracy']:.2%}",
         f"{resnext_results['classification_report']['macro avg']['f1-score']:.2%}",
         f"{resnext_results['classification_report']['weighted avg']['f1-score']:.2%}",
         f"Improvement: +{(resnext_results['accuracy']-majority_acc)*100:.2f} pp accuracy"],
        ['X3D-M',
         f"{x3d_results['accuracy']:.2%}",
         f"{x3d_results['classification_report']['macro avg']['f1-score']:.2%}",
         f"{x3d_results['classification_report']['weighted avg']['f1-score']:.2%}",
         f"Improvement: +{(x3d_results['accuracy']-majority_acc)*100:.2f} pp accuracy"],
    ]
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                    colWidths=[0.22, 0.12, 0.12, 0.12, 0.35])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.8)
    
    # Style header
    for i in range(5):
        table[(0, i)].set_facecolor('#2C3E50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style baseline rows (gray background)
    for row in [2, 3, 4]:
        for col in range(5):
            table[(row, col)].set_facecolor('#E8E8E8')
    
    # Style model rows (green background)
    for row in [6, 7]:
        for col in range(5):
            table[(row, col)].set_facecolor('#D5F4E6')
    
    # Bold the model names
    table[(6, 0)].set_text_props(weight='bold')
    table[(7, 0)].set_text_props(weight='bold')
    
    # Add legend
    ax_legend = fig.add_axes([0.1, 0.12, 0.8, 0.08])
    ax_legend.axis('off')
    legend_text = "Note: 'pp' = percentage points. Models trained on medium subset (2,788 samples). Tested on full validation set."
    ax_legend.text(0.5, 0.5, legend_text, ha='center', va='center', fontsize=9, style='italic',
                  bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
    
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()
    
    # Page 2: Per-Class F1 Comparison
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Per-Class F1 Score vs Baseline (Medium Subset Training)', fontsize=18, fontweight='bold', y=0.96)
    
    ax = fig.add_axes([0.05, 0.35, 0.9, 0.55])
    ax.axis('tight')
    ax.axis('off')
    
    table_data = [
        ['Class', 'Test Support', 'Train %', 'Majority\nBaseline', 'ResNeXt-101', 'X3D-M'],
    ]
    
    for class_name in class_names:
        support = int(resnext_results['classification_report'][class_name]['support'])
        freq = class_dist[class_name]
        baseline_f1 = majority_weighted_f1 if class_name == majority_class else 0.0
        resnext_f1 = resnext_results['classification_report'][class_name]['f1-score']
        x3d_f1 = x3d_results['classification_report'][class_name]['f1-score']
        
        table_data.append([
            class_name,
            f"{support:,}",
            f"{freq:.1%}",
            f"{baseline_f1:.2%}",
            f"{resnext_f1:.2%}",
            f"{x3d_f1:.2%}"
        ])
    
    # Add separator and averages
    table_data.append(['', '', '', '', '', ''])
    table_data.append([
        'Macro Average',
        '',
        '',
        f"{majority_macro_f1:.2%}",
        f"{resnext_results['classification_report']['macro avg']['f1-score']:.2%}",
        f"{x3d_results['classification_report']['macro avg']['f1-score']:.2%}"
    ])
    table_data.append([
        'Weighted Average',
        '',
        '',
        f"{majority_weighted_f1:.2%}",
        f"{resnext_results['classification_report']['weighted avg']['f1-score']:.2%}",
        f"{x3d_results['classification_report']['weighted avg']['f1-score']:.2%}"
    ])
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                    colWidths=[0.25, 0.12, 0.12, 0.15, 0.15, 0.15])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(6):
        table[(0, i)].set_facecolor('#2C3E50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Highlight model columns
    for row in range(1, len(table_data)):
        if row != len(table_data) - 3:  # Skip separator
            table[(row, 4)].set_facecolor('#E8F4F8')  # ResNeXt
            table[(row, 5)].set_facecolor('#D5F4E6')  # X3D
    
    # Bold averages
    for col in range(6):
        table[(len(table_data)-2, col)].set_text_props(weight='bold')
        table[(len(table_data)-1, col)].set_text_props(weight='bold')
    
    # Add note
    ax_note = fig.add_axes([0.1, 0.15, 0.8, 0.12])
    ax_note.axis('off')
    note_text = f"""Key Observations (Medium Subset - 2,788 training samples):
    • Training distribution: Normal {class_dist['Normal']:.1%}, Dissim_sac {class_dist['Dissimulation sac']:.1%}
    • ResNeXt-101: {resnext_results['accuracy']:.1%} accuracy ({(resnext_results['accuracy']-majority_acc)*100:+.1f} pp vs baseline)
    • X3D-M: {x3d_results['accuracy']:.1%} accuracy ({(x3d_results['accuracy']-majority_acc)*100:+.1f} pp vs baseline)
    • Winner: {'X3D-M' if x3d_results['accuracy'] > resnext_results['accuracy'] else 'ResNeXt-101'} by {abs(x3d_results['accuracy']-resnext_results['accuracy'])*100:.1f} pp"""
    ax_note.text(0.05, 0.5, note_text, ha='left', va='center', fontsize=10,
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()
    
    # Page 3: Visual Comparison Bar Charts
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.5))
    fig.suptitle('Visual Performance Comparison (Medium Subset)', fontsize=16, fontweight='bold')
    
    # Overall metrics comparison
    ax = axes[0]
    metrics = ['Accuracy', 'Macro F1', 'Weighted F1']
    baseline_vals = [majority_acc, majority_macro_f1, majority_weighted_f1]
    resnext_vals = [
        resnext_results['accuracy'],
        resnext_results['classification_report']['macro avg']['f1-score'],
        resnext_results['classification_report']['weighted avg']['f1-score']
    ]
    x3d_vals = [
        x3d_results['accuracy'],
        x3d_results['classification_report']['macro avg']['f1-score'],
        x3d_results['classification_report']['weighted avg']['f1-score']
    ]
    
    x = np.arange(len(metrics))
    width = 0.25
    
    bars1 = ax.bar(x - width, baseline_vals, width, label='Majority Baseline', color='#FF6B6B', alpha=0.8)
    bars2 = ax.bar(x, resnext_vals, width, label='ResNeXt-101', color='#4ECDC4', alpha=0.8)
    bars3 = ax.bar(x + width, x3d_vals, width, label='X3D-M', color='#45B7D1', alpha=0.8)
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1%}', ha='center', va='bottom', fontsize=8)
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Overall Metrics', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    
    # Per-class F1 comparison
    ax = axes[1]
    class_short = ['Normal', 'Dissim_sac', 'Dissim_haut', 'Dissim_bas']
    baseline_class_f1 = [majority_weighted_f1 if name == majority_class else 0.0 for name in class_names]
    resnext_class_f1 = [resnext_results['classification_report'][name]['f1-score'] for name in class_names]
    x3d_class_f1 = [x3d_results['classification_report'][name]['f1-score'] for name in class_names]
    
    x = np.arange(len(class_names))
    width = 0.25
    
    bars1 = ax.bar(x - width, baseline_class_f1, width, label='Majority Baseline', color='#FF6B6B', alpha=0.8)
    bars2 = ax.bar(x, resnext_class_f1, width, label='ResNeXt-101', color='#4ECDC4', alpha=0.8)
    bars3 = ax.bar(x + width, x3d_class_f1, width, label='X3D-M', color='#45B7D1', alpha=0.8)
    
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('Per-Class F1 Scores', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_short, rotation=15, ha='right')
    ax.legend(loc='upper left')
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

print(f"✓ Baseline comparison PDF generated: {pdf_filename}")
print(f"  - Using medium subset stats (2,788 training samples)")
print(f"  - ResNeXt-101 accuracy: {resnext_results['accuracy']:.2%}")
print(f"  - X3D-M accuracy: {x3d_results['accuracy']:.2%}")
print(f"  - Baseline (majority): {majority_acc:.2%}")


