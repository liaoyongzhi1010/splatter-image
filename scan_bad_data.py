#!/usr/bin/env python3
"""
扫描数据集，找出有问题的对象（透明图片、损坏文件等）
"""
import os
import glob
from PIL import Image
import numpy as np
from tqdm import tqdm
import json

DATA_ROOT = "/home/rendering_splatter_image_backup"

def check_object(obj_path):
    """
    检查一个对象的所有图片
    返回: (is_bad, reason, stats)
    """
    obj_id = os.path.basename(obj_path)

    # 检查是否有12张图片
    png_files = sorted(glob.glob(os.path.join(obj_path, "*.png")))
    if len(png_files) != 12:
        return True, f"图片数量不对: {len(png_files)}/12", {}

    stats = {
        'input_coverage': [],  # 0-5视角的覆盖率
        'target_coverage': [], # 6-11视角的覆盖率
        'all_coverage': []     # 所有视角的覆盖率
    }

    for i, png_file in enumerate(png_files):
        try:
            img = Image.open(png_file)
            img_array = np.array(img)

            # 检查alpha通道
            if img_array.shape[-1] != 4:
                return True, f"图片{i:03d}没有alpha通道", stats

            alpha = img_array[:, :, 3]
            non_zero = np.count_nonzero(alpha)
            total = alpha.size
            coverage = non_zero / total * 100

            stats['all_coverage'].append(coverage)
            if i < 6:
                stats['input_coverage'].append(coverage)
            else:
                stats['target_coverage'].append(coverage)

        except Exception as e:
            return True, f"读取图片{i:03d}失败: {str(e)}", stats

    # 检查是否有问题
    # 规则1: 任何一张监督视角完全透明
    if any(c == 0 for c in stats['target_coverage']):
        return True, "监督视角有完全透明图片", stats

    # 规则2: 所有输入视角完全透明
    if all(c == 0 for c in stats['input_coverage']):
        return True, "所有输入视角完全透明", stats

    # 规则3: 平均覆盖率太低（<5%）
    avg_coverage = np.mean(stats['all_coverage'])
    if avg_coverage < 5.0:
        return True, f"平均覆盖率太低: {avg_coverage:.2f}%", stats

    return False, "", stats

def scan_dataset():
    """扫描整个数据集"""
    # 获取所有对象目录
    all_objects = sorted([d for d in os.listdir(DATA_ROOT)
                         if os.path.isdir(os.path.join(DATA_ROOT, d))
                         and not d.endswith('.json')])

    print(f"开始扫描 {len(all_objects)} 个对象...")

    bad_objects = []
    good_objects = []

    for obj_id in tqdm(all_objects):
        obj_path = os.path.join(DATA_ROOT, obj_id)
        is_bad, reason, stats = check_object(obj_path)

        if is_bad:
            bad_objects.append({
                'id': obj_id,
                'reason': reason,
                'stats': stats
            })
        else:
            good_objects.append(obj_id)

    # 保存结果
    print(f"\n扫描完成!")
    print(f"总对象数: {len(all_objects)}")
    print(f"好数据: {len(good_objects)} ({len(good_objects)/len(all_objects)*100:.2f}%)")
    print(f"坏数据: {len(bad_objects)} ({len(bad_objects)/len(all_objects)*100:.2f}%)")

    # 保存黑名单
    blacklist_file = os.path.join(os.path.dirname(__file__), 'data_blacklist.json')
    with open(blacklist_file, 'w') as f:
        json.dump({
            'bad_objects': [obj['id'] for obj in bad_objects],
            'details': bad_objects
        }, f, indent=2)

    print(f"\n黑名单已保存到: {blacklist_file}")

    # 打印前20个坏数据的详情
    print(f"\n前20个坏数据的详情:")
    for obj in bad_objects[:20]:
        print(f"  {obj['id']}: {obj['reason']}")

    return bad_objects, good_objects

if __name__ == "__main__":
    bad_objects, good_objects = scan_dataset()
