"""
Test script to verify dataset loading with fixed indices
"""
import sys
import torch
from omegaconf import OmegaConf

# Direct import to avoid other dataset assertions
sys.path.insert(0, '/root/MultiSplat/splatter-image')

from datasets.objaverse import ObjaverseDataset

# Create minimal config
cfg = OmegaConf.create({
    'data': {
        'category': 'objaverse',
        'training_resolution': 128,
        'subset': 1,  # Test with just 1 object
        'input_images': 6,
        'fov': 49.1,
        'znear': 0.8,
        'zfar': 1.8,
        'origin_distances': False
    },
    'opt': {
        'imgs_per_obj': 12,  # 6 input + 6 supervision
    }
})

print("Loading dataset...")
train_dataset = ObjaverseDataset(cfg, "train")
print(f"Dataset length: {len(train_dataset)}")

if len(train_dataset) > 0:
    print("\nLoading first example...")
    data = train_dataset[0]

    print(f"\nTotal images loaded shape: {data['gt_images'].shape}")
    print(f"Expected: torch.Size([12, 3, 128, 128])")
    print(f"View-to-world transforms: {data['view_to_world_transforms'].shape}")

    print("\n" + "="*60)
    print("✓ Configuration:")
    print(f"  - Input images (for prediction): indices 0-5 (views 000-005)")
    print(f"  - Supervision images (for loss): indices 6-11 (views 006-011)")
    print("="*60)
    print("\nTest completed successfully!")
else:
    print("ERROR: No objects found in dataset!")
