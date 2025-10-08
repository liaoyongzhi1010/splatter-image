# 数据流验证文档 - 6视图训练

假设：一个物体有12张图片（000.png - 011.png）+ 12个相机矩阵（000.npy - 011.npy）

## 📂 第一步：磁盘加载（datasets/objaverse.py）

### `__getitem__(index)` - Line 210-235

```python
# 1. 构建路径
filename = "/home/rendering_splatter_image/物体ID/"
paths = sorted(glob.glob(filename + '/*.png'))
# ✅ 结果：paths = ['000.png', '001.png', ..., '011.png'] (排序后按顺序)

# 2. 确定加载数量
if dataset_name == "train":
    num_views = self.imgs_per_obj_train  # = 12 (从配置文件)
# ✅ num_views = 12

# 3. 调用加载函数
images_and_camera_poses = self.load_imgs_and_convert_cameras(paths, num_views=12)
```

---

## 🔄 第二步：图像和相机加载（datasets/objaverse.py:72-154）

### `load_imgs_and_convert_cameras(paths, num_views=12)`

```python
# 1. 确定索引顺序
if dataset_name != "train":
    indexes = torch.arange(num_views)  # val/test: [0,1,2,...,11]
else:
    # ✅ 训练模式：固定顺序（我们的修改）
    indexes = torch.arange(num_views)  # [0,1,2,...,11]
    # 注释掉的原始代码：
    # indexes = torch.randperm(len(paths))[:num_views]  # 随机打乱
    # indexes = torch.cat([indexes[:input_images], indexes])  # 重复前N个

# 2. 循环加载12张图片
for i in indexes:  # i = 0, 1, 2, ..., 11
    # 加载图片
    img = Image.open(paths[i])  # 打开 000.png, 001.png, ...
    img = resize(img, 128)  # 缩放到128x128
    img = to_tensor(img) / 255.0  # 转为 [0,1] 范围的tensor
    imgs.append(img[:3, ...])  # RGB通道

    # 加载相机矩阵
    w2c = np.load(paths[i].replace('png', 'npy'))  # 加载对应的.npy文件
    # ... 坐标系转换 ...
    world_view_transforms.append(world_view_transform)

# 3. Stack成batch
imgs = torch.stack(imgs)  # Shape: [12, 3, 128, 128]
world_view_transforms = torch.stack(world_view_transforms)  # Shape: [12, 4, 4]

# 4. 返回字典
return {
    "gt_images": imgs,  # ✅ [12, 3, 128, 128] - 按顺序的12张图
    "world_view_transforms": world_view_transforms,
    "view_to_world_transforms": view_world_transforms,
    # ... 其他相机参数 ...
}
```

**✅ 关键点**：
- `gt_images[0]` = 000.png（第一个视图）
- `gt_images[5]` = 005.png（第六个视图）
- `gt_images[6]` = 006.png（第七个视图）
- `gt_images[11]` = 011.png（第十二个视图）

---

## 🎯 第三步：训练循环使用数据（train_network.py）

### 准备输入数据（Line 169-184）

```python
# DataLoader返回的data：
data = {
    "gt_images": [batch_size, 12, 3, 128, 128],  # 例如：[4, 12, 3, 128, 128]
    "view_to_world_transforms": [batch_size, 12, 4, 4],
    "source_cv2wT_quat": [batch_size, 12, 4],  # 相机旋转四元数
    # ...
}

# ========== 提取前6个视图作为输入 ==========
cfg.data.input_images = 6

# 1. 提取相机参数（只取前6个）
rot_transform_quats = data["source_cv2wT_quat"][:, :6]
# Shape: [batch_size, 6, 4] ✅

# 2. 提取输入图像（只取前6个）
input_images = data["gt_images"][:, :6, ...]
# Shape: [batch_size, 6, 3, 128, 128] ✅
# 对应：000.png, 001.png, 002.png, 003.png, 004.png, 005.png

# 3. 提取相机变换矩阵（只取前6个）
view_to_world_transforms_input = data["view_to_world_transforms"][:, :6, ...]
# Shape: [batch_size, 6, 4, 4] ✅
```

### 模型前向传播（Line 181-184）

```python
# ========== 将前6个视图输入模型 ==========
gaussian_splats = gaussian_predictor(
    input_images,  # [batch, 6, 3, 128, 128] - 前6个视图
    data["view_to_world_transforms"][:, :6, ...],  # 前6个相机
    rot_transform_quats,  # 前6个相机旋转
    focals_pixels_pred  # 焦距
)

# ✅ 模型输出：预测的3D Gaussian Splats
# gaussian_splats = {
#     "xyz": [batch, N_gaussians, 3],
#     "scaling": [batch, N_gaussians, 3],
#     "rotation": [batch, N_gaussians, 4],
#     "features": [batch, N_gaussians, ...],
#     ...
# }
```

### 渲染和损失计算（Line 204-233）

```python
# ========== 使用后6个视图计算损失 ==========
for b_idx in range(batch_size):  # 遍历batch中每个样本
    gaussian_splat_batch = {k: v[b_idx] for k, v in gaussian_splats.items()}

    # ✅ 循环：从第6个视图到第11个视图（索引6-11）
    for r_idx in range(cfg.data.input_images, data["gt_images"].shape[1]):
        # r_idx = 6, 7, 8, 9, 10, 11

        # 1. 使用预测的3D Gaussians渲染到第r_idx个视角
        image = render_predicted(
            gaussian_splat_batch,
            data["world_view_transforms"][b_idx, r_idx],  # 第r_idx个相机
            data["full_proj_transforms"][b_idx, r_idx],
            data["camera_centers"][b_idx, r_idx],
            background
        )["render"]
        # ✅ 渲染出的图像：从3D Gaussians投影到第r_idx个视角

        # 2. 提取ground truth
        gt_image = data["gt_images"][b_idx, r_idx]
        # ✅ gt_image = 006.png, 007.png, ..., 011.png（依次）

        rendered_images.append(image)
        gt_images.append(gt_image)

# 3. 计算损失
rendered_images = torch.stack(rendered_images)  # [batch*6, 3, 128, 128]
gt_images = torch.stack(gt_images)  # [batch*6, 3, 128, 128]

l12_loss = loss_fn(rendered_images, gt_images)  # L2损失
# ✅ 比较：渲染图 vs ground truth (006-011.png)
```

---

## 📊 数据流总结图

```
磁盘文件 (12个)
  ↓
000.png, 001.png, ..., 011.png  (排序后)
  ↓
load_imgs_and_convert_cameras()
  ↓
gt_images: [12, 3, 128, 128]  (索引0-11按顺序)
  ↓
========================================
训练时切片
========================================
  ↓
输入部分: gt_images[:, :6, ...]
  → 000.png - 005.png (索引0-5)
  → 输入到模型
  → 预测3D Gaussian Splats
  ↓
监督部分: gt_images[:, 6:, ...]
  → 006.png - 011.png (索引6-11)
  → 用于计算渲染损失
  ↓
Loss = L2(渲染图, GT图) + LPIPS(...)
```

---

## ✅ 验证清单

- [x] **12张图片按顺序加载**：sorted(glob.glob()) 确保000-011顺序
- [x] **前6个作为输入**：`data["gt_images"][:, :6, ...]` (索引0-5)
- [x] **后6个作为监督**：`for r_idx in range(6, 12)` (索引6-11)
- [x] **模型接收6个视图**：input_images shape = [batch, 6, 3, 128, 128]
- [x] **渲染损失用后6个视图**：与006-011.png对比
- [x] **配置参数正确**：
  - `cfg.data.input_images = 6`
  - `cfg.opt.imgs_per_obj = 12`

---

## ⚠️ 关键修改确认

### 修改前（原始代码）：
```python
indexes = torch.randperm(len(paths))[:num_views]  # 随机打乱
indexes = torch.cat([indexes[:input_images], indexes])  # 重复
# 问题：每个epoch视图顺序都不同，无法固定000-005作为输入
```

### 修改后（当前代码）：
```python
indexes = torch.arange(num_views)  # 固定顺序 [0,1,2,...,11]
# ✅ 每次都是000-005作为输入，006-011作为监督
```

---

## 🚀 结论

**数据流完全正确！**

1. ✅ 12张图片按文件名排序加载（000-011）
2. ✅ 前6张（000-005）始终作为模型输入
3. ✅ 后6张（006-011）始终作为监督信号
4. ✅ 训练循环正确切片和使用数据
5. ✅ 损失函数正确计算渲染图与GT的差异

**可以开始训练！**
