# 4卡A40机器训练配置指南

## 📋 概述
本指南用于在4卡A40机器上设置和运行6-view Splatter-Image训练。

**分支**: `fix-nan-training-clean-data`
**硬件**: 4x NVIDIA A40 (48GB each)
**数据集**: Objaverse-LVIS (35,065 清洁对象 + 355 验证对象)

---

## 🚀 快速开始

### 1. 克隆仓库并切换分支

```bash
# 克隆仓库
git clone git@github.com:liaoyongzhi1010/splatter-image.git
cd splatter-image

# 切换到训练分支
git checkout fix-nan-training-clean-data

# 验证分支
git branch
# 应该显示 * fix-nan-training-clean-data
```

### 2. 创建conda环境

```bash
# 创建环境
conda create -n splatter-image python=3.8 -y
conda activate splatter-image

# 安装PyTorch (CUDA 11.8)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# 安装依赖
pip install -r requirements.txt
pip install lightning hydra-core omegaconf wandb lpips ema-pytorch
```

### 3. 准备数据集

**重要**: 确保数据集路径正确

```bash
# 检查数据集是否存在
ls /home/rendering_splatter_image_backup | head -5

# 如果数据集不在这个路径，需要修改配置文件
vim datasets/objaverse.py
# 修改第16行: OBJAVERSE_ROOT = "/your/actual/data/path"
```

### 4. 配置WandB (可选但推荐)

```bash
wandb login
# 输入你的WandB API key
```

### 5. 开始训练

#### 选项A: 使用4卡DDP训练 (推荐)

```bash
# 修改配置以使用4卡
python train_network.py \
  +dataset=custom_6view \
  cam_embd=pose_pos \
  general.num_devices=4 \
  general.mixed_precision=false \
  opt.batch_size=4
```

**训练速度估算 (4卡DDP)**:
- 单卡batch_size=4: 约1.1秒/iter
- 4卡DDP batch_size=4: 约0.3-0.4秒/iter (3-4倍加速)
- 200k iterations: 约 **22-30小时** (1-1.25天)

#### 选项B: 使用单卡训练 (如果DDP有问题)

```bash
python train_network.py \
  +dataset=custom_6view \
  cam_embd=pose_pos \
  general.num_devices=1 \
  general.mixed_precision=false \
  opt.batch_size=4
```

---

## 📊 关键配置说明

### 已修复的问题

1. **NaN训练问题** ✅
   - 原因: FP16混合精度导致数值不稳定
   - 解决: 使用FP32全精度 (`general.mixed_precision=false`)

2. **坏数据过滤** ✅
   - 已过滤: 10,733个有问题的对象 (23.26%)
   - 规则: 透明图片、缺失alpha通道、覆盖率<5%
   - 黑名单: `data_blacklist.json` (10.2MB)

3. **训练稳定性** ✅
   - 梯度裁剪: max_norm=1.0
   - NaN检测: loss/gradients/parameters三重检测

### 数据配置

- **数据路径**: `/home/rendering_splatter_image_backup`
- **训练集**: 35,065 对象 (99%)
- **验证集**: 355 对象 (1%)
- **Input views**: 000-005 (6张图片)
- **Supervision views**: 006-011 (6张图片)
- **分辨率**: 128x128

### 训练参数

```yaml
data:
  input_images: 6          # 输入视角数量
  training_resolution: 128  # 训练分辨率
  fov: 49.134342641202636  # 视场角
  znear: 0.8
  zfar: 3.2

opt:
  imgs_per_obj: 12         # 总视角数: 6 input + 6 supervision
  batch_size: 4            # 每个GPU的batch size
  base_lr: 0.00005         # 学习率
  iterations: 200001       # Stage 1迭代次数
  lambda_lpips: 0.0        # Stage 1不使用LPIPS
```

---

## 🔧 调整批大小以适应GPU内存

### 4卡A40配置建议

```bash
# 推荐配置 (每卡batch_size=8)
python train_network.py \
  +dataset=custom_6view \
  cam_embd=pose_pos \
  general.num_devices=4 \
  general.mixed_precision=false \
  opt.batch_size=8

# 如果OOM，降低batch_size
python train_network.py \
  +dataset=custom_6view \
  cam_embd=pose_pos \
  general.num_devices=4 \
  general.mixed_precision=false \
  opt.batch_size=6
```

**内存使用参考**:
- batch_size=4: ~36GB/48GB (安全)
- batch_size=6: ~42GB/48GB (接近上限)
- batch_size=8: ~45-48GB/48GB (可能OOM)

---

## 📈 监控训练

### 查看训练日志

```bash
# 实时查看训练输出
tail -f nohup.out

# 检查是否有NaN错误
grep -i "nan\|error" nohup.out

# 查看最新迭代
tail -20 nohup.out | grep "iteration"
```

### WandB监控

训练会自动上传到WandB，可以在线查看:
- Loss曲线
- 渲染结果
- 训练速度

### 检查训练进程

```bash
# 查看GPU使用情况
nvidia-smi

# 查看训练进程
ps aux | grep train_network.py

# 查看checkpoint
ls -lh experiments_out/*/model_*.pth
```

---

## 🎯 Stage 2: LPIPS微调

Stage 1完成后（200k iterations），进行Stage 2微调：

```bash
# 找到Stage 1的checkpoint路径
STAGE1_CKPT=$(find experiments_out -name "model_latest.pth" | head -1 | xargs dirname)
echo "Stage 1 checkpoint: $STAGE1_CKPT"

# 修改Stage 2配置
vim configs/experiment/lpips_custom_6view.yaml
# 更新 opt.pretrained_ckpt 为上面找到的路径

# 开始Stage 2训练
python train_network.py \
  +dataset=custom_6view \
  cam_embd=pose_pos \
  +experiment=lpips_custom_6view \
  general.num_devices=4 \
  general.mixed_precision=false
```

**Stage 2参数**:
- Iterations: 30,001 (约3-4小时)
- LPIPS weight: 0.34
- Learning rate: 0.000063 (lower)

---

## 🐛 故障排除

### 问题1: NaN在训练早期出现

**症状**:
```
ERROR: Found NaN gradient at iteration 44
```

**解决**:
✅ 已修复 - 使用FP32精度和梯度裁剪

### 问题2: 数据加载错误

**症状**:
```
FileNotFoundError: [Errno 2] No such file or directory
```

**解决**:
```bash
# 检查数据路径
vim datasets/objaverse.py
# 修改第16行的 OBJAVERSE_ROOT
```

### 问题3: OOM (内存溢出)

**症状**:
```
RuntimeError: CUDA out of memory
```

**解决**:
```bash
# 降低batch_size
python train_network.py ... opt.batch_size=4  # 或更小
```

### 问题4: DDP训练失败

**症状**:
```
RuntimeError: NCCL error
```

**解决**:
```bash
# 使用单卡训练
python train_network.py ... general.num_devices=1

# 或设置NCCL环境变量
export NCCL_DEBUG=INFO
export NCCL_P2P_DISABLE=1
```

---

## 📝 训练检查清单

训练开始前，请确认：

- [ ] Git分支正确: `fix-nan-training-clean-data`
- [ ] Conda环境已激活: `splatter-image`
- [ ] 数据路径正确: `/home/rendering_splatter_image_backup`
- [ ] 黑名单文件存在: `data_blacklist.json` (10.2MB)
- [ ] GPU可用: `nvidia-smi` 显示4张A40
- [ ] WandB已登录 (可选)
- [ ] 配置文件正确: `mixed_precision=false`

---

## 🎓 关键文件说明

| 文件 | 说明 |
|------|------|
| `scan_bad_data.py` | 数据集扫描脚本，识别有问题的对象 |
| `data_blacklist.json` | 10,733个坏数据的黑名单 (10.2MB) |
| `datasets/objaverse.py` | 数据集加载器，已加入黑名单过滤 |
| `train_network.py` | 训练脚本，已加入NaN检测和梯度裁剪 |
| `configs/dataset/custom_6view.yaml` | 6-view训练配置 |

---

## 💡 优化建议

1. **增加batch_size**: 如果内存允许，可以尝试 `batch_size=8` 来加速训练
2. **使用DDP**: 4卡DDP可以将训练时间从2.5天缩短到1天
3. **监控WandB**: 实时查看训练曲线，及早发现问题
4. **定期保存**: 默认每1000 iterations保存checkpoint

---

## 📞 问题反馈

如遇到任何问题，请检查：
1. 训练日志: `tail -100 nohup.out`
2. WandB dashboard
3. GPU状态: `nvidia-smi`

所有修改已提交到分支: **`fix-nan-training-clean-data`**
