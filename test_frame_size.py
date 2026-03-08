"""
Test script to verify model-specific frame sizes
"""
from config import ClassificationConfig

# Test different model types
models_to_test = [
    ('x3d', 'M', None),
    ('i3d', None, None),
    ('resnext', None, 101),
    ('vit', None, None),
]

print("=" * 70)
print("Testing Model-Specific Frame Sizes")
print("=" * 70)

for model_type, model_size, model_depth in models_to_test:
    # Set model type
    ClassificationConfig.MODEL_TYPE = model_type
    if model_size:
        ClassificationConfig.MODEL_SIZE = model_size
    if model_depth:
        ClassificationConfig.MODEL_DEPTH = model_depth
    
    # Get frame size
    frame_size = ClassificationConfig.get_frame_size()
    
    model_desc = model_type.upper()
    if model_size:
        model_desc += f"-{model_size}"
    if model_depth:
        model_desc += f"-{model_depth}"
    
    print(f"{model_desc:20s} -> Frame Size: {frame_size}")

print("=" * 70)
print("\nExpected Results:")
print("  X3D-M:      (224, 224)")
print("  I3D:        (224, 224)")
print("  ResNeXt-101: (112, 112)")
print("  ViT:        (336, 336)  ← ViT-L-14-336 detected!")
print("=" * 70)


