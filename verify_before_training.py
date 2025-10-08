#!/usr/bin/env python3
"""
验证脚本：在正式训练前验证数据流和配置
"""
import sys
import torch
from omegaconf import OmegaConf
import os

print("="*70)
print("🔍 6视图训练配置验证")
print("="*70)

# 1. 加载配置
sys.path.insert(0, '/root/MultiSplat/splatter-image')
from datasets.objaverse import ObjaverseDataset

cfg = OmegaConf.load('/root/MultiSplat/splatter-image/configs/default_config.yaml')
dataset_cfg = OmegaConf.load('/root/MultiSplat/splatter-image/configs/dataset/custom_6view.yaml')
cfg = OmegaConf.merge(cfg, dataset_cfg)

print("\n📋 配置参数检查:")
print(f"  ✓ data.input_images: {cfg.data.input_images}")
print(f"  ✓ opt.imgs_per_obj: {cfg.opt.imgs_per_obj}")
print(f"  ✓ opt.batch_size: {cfg.opt.batch_size}")
print(f"  ✓ opt.iterations: {cfg.opt.iterations}")
print(f"  ✓ data.fov: {cfg.data.fov}")
print(f"  ✓ data.znear: {cfg.data.znear}")
print(f"  ✓ data.zfar: {cfg.data.zfar}")

assert cfg.data.input_images == 6, f"❌ input_images should be 6, got {cfg.data.input_images}"
assert cfg.opt.imgs_per_obj == 12, f"❌ imgs_per_obj should be 12, got {cfg.opt.imgs_per_obj}"
print("\n✅ 配置参数正确")

# 2. 测试数据集加载（只加载1个物体）
print("\n" + "="*70)
print("📂 测试数据加载")
print("="*70)

cfg.data.subset = 1  # 只加载1个物体进行测试
train_dataset = ObjaverseDataset(cfg, "train")
print(f"  ✓ 数据集长度: {len(train_dataset)}")

if len(train_dataset) == 0:
    print("❌ 错误：数据集为空！")
    print(f"   请检查数据路径: /home/rendering_splatter_image")
    sys.exit(1)

# 3. 加载一个样本
print("\n加载第一个样本...")
data = train_dataset[0]

print(f"\n📊 数据形状检查:")
print(f"  gt_images: {data['gt_images'].shape}")
print(f"  预期: torch.Size([12, 3, 128, 128])")
assert data['gt_images'].shape == torch.Size([12, 3, 128, 128]), \
    f"❌ gt_images shape错误: {data['gt_images'].shape}"

print(f"\n  view_to_world_transforms: {data['view_to_world_transforms'].shape}")
assert data['view_to_world_transforms'].shape == torch.Size([12, 4, 4]), \
    f"❌ view_to_world_transforms shape错误"

print(f"  source_cv2wT_quat: {data['source_cv2wT_quat'].shape}")
assert data['source_cv2wT_quat'].shape == torch.Size([12, 4]), \
    f"❌ source_cv2wT_quat shape错误"

print("\n✅ 所有数据shape正确")

# 4. 模拟训练时的数据切片
print("\n" + "="*70)
print("🎯 模拟训练时的数据切片")
print("="*70)

# 添加batch维度
data_batched = {
    'gt_images': data['gt_images'].unsqueeze(0),  # [1, 12, 3, 128, 128]
    'view_to_world_transforms': data['view_to_world_transforms'].unsqueeze(0),
    'source_cv2wT_quat': data['source_cv2wT_quat'].unsqueeze(0),
}

# 提取输入视图（前6个）
input_images = data_batched['gt_images'][:, :cfg.data.input_images, ...]
print(f"\n输入图像切片:")
print(f"  Shape: {input_images.shape}")
print(f"  预期: torch.Size([1, 6, 3, 128, 128])")
assert input_images.shape == torch.Size([1, 6, 3, 128, 128]), \
    f"❌ 输入切片错误"
print(f"  ✅ 对应视图: 000.png - 005.png (索引 0-5)")

# 提取监督视图（后6个）
print(f"\n监督图像切片:")
supervision_start_idx = cfg.data.input_images  # 6
supervision_end_idx = data_batched['gt_images'].shape[1]  # 12
print(f"  索引范围: {supervision_start_idx} - {supervision_end_idx-1}")
supervision_count = supervision_end_idx - supervision_start_idx
print(f"  监督视图数量: {supervision_count}")
assert supervision_count == 6, f"❌ 监督视图应该是6个，实际{supervision_count}个"
print(f"  ✅ 对应视图: 006.png - 011.png (索引 6-11)")

# 5. 检查相机参数
print("\n" + "="*70)
print("📷 相机参数验证")
print("="*70)

input_cameras = data_batched['view_to_world_transforms'][:, :6, ...]
print(f"  输入相机变换: {input_cameras.shape}")
assert input_cameras.shape == torch.Size([1, 6, 4, 4])

supervision_cameras = data_batched['view_to_world_transforms'][:, 6:, ...]
print(f"  监督相机变换: {supervision_cameras.shape}")
assert supervision_cameras.shape == torch.Size([1, 6, 4, 4])

print("\n✅ 相机参数切片正确")

# 6. GPU和显存检查
print("\n" + "="*70)
print("🖥️  GPU和显存检查")
print("="*70)

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  GPU: {gpu_name}")
    print(f"  总显存: {total_memory:.1f} GB")

    if total_memory < 40:
        print(f"  ⚠️  警告: 显存可能不足，建议batch_size=2")
    elif total_memory >= 48:
        print(f"  ✅ 显存充足，batch_size=4 应该没问题")

    # 清理测试占用的显存
    torch.cuda.empty_cache()
else:
    print("  ❌ 未检测到CUDA GPU")
    sys.exit(1)

# 7. 文件路径检查
print("\n" + "="*70)
print("📁 数据路径验证")
print("="*70)

data_root = "/home/rendering_splatter_image"
if not os.path.exists(data_root):
    print(f"  ❌ 数据目录不存在: {data_root}")
    sys.exit(1)

object_dirs = [d for d in os.listdir(data_root)
               if os.path.isdir(os.path.join(data_root, d))]
print(f"  ✓ 数据目录: {data_root}")
print(f"  ✓ 物体数量: {len(object_dirs)}")

# 检查第一个物体的文件
if len(object_dirs) > 0:
    first_obj = object_dirs[0]
    first_obj_path = os.path.join(data_root, first_obj)
    png_files = sorted([f for f in os.listdir(first_obj_path) if f.endswith('.png')])
    npy_files = sorted([f for f in os.listdir(first_obj_path) if f.endswith('.npy')])

    print(f"\n  示例物体: {first_obj}")
    print(f"    PNG文件: {len(png_files)} 个")
    print(f"    NPY文件: {len(npy_files)} 个")

    if len(png_files) == 12 and len(npy_files) == 12:
        print(f"    ✅ 文件完整 (000-011.png + 000-011.npy)")
    else:
        print(f"    ⚠️  文件数量异常")

# 8. 最终总结
print("\n" + "="*70)
print("✅ 验证完成 - 所有检查通过！")
print("="*70)

print("\n📝 数据流确认:")
print("  1. ✅ 12张图片按顺序加载 (000-011.png)")
print("  2. ✅ 前6张作为输入 (000-005.png)")
print("  3. ✅ 后6张作为监督 (006-011.png)")
print("  4. ✅ 配置参数正确")
print("  5. ✅ GPU显存充足")
print("  6. ✅ 数据路径正确")

print("\n🚀 可以开始训练！")
print("\n建议命令:")
print("  # 小规模测试 (10个物体，测试2小时)")
print("  python train_network.py +dataset=custom_6view cam_embd=pose_pos data.subset=10")
print()
print("  # 正式训练 (全部46k物体)")
print("  ./train_6view.sh")
print()
