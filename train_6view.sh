#!/bin/bash
# Training script for 6-view Splatter-image model
# Dataset: Objaverse-LVIS 46k objects
# Hardware: RTX A6000 48GB
# Views 000-005: input for prediction
# Views 006-011: supervision targets

set -e  # Exit on error

echo "========================================================================"
echo "Splatter-image 6-view Training Pipeline"
echo "========================================================================"
echo "Dataset: Objaverse-LVIS (46,209 objects)"
echo "GPU: RTX A6000 48GB"
echo "Configuration:"
echo "  - Input views: 6 (000-005)"
echo "  - Supervision views: 6 (006-011)"
echo "  - Batch size: 4"
echo "  - Stage 1: 200k iterations (~139 hours)"
echo "  - Stage 2: 30k iterations (~21 hours)"
echo "========================================================================"
echo ""

# Stage 1: Train without LPIPS
echo "🚀 Starting Stage 1: Training without LPIPS..."
echo "Command: python train_network.py +dataset=custom_6view cam_embd=pose_pos"
echo ""

python train_network.py +dataset=custom_6view cam_embd=pose_pos

echo ""
echo "========================================================================"
echo "✅ Stage 1 completed!"
echo "========================================================================"
echo ""
echo "Next steps for Stage 2 (LPIPS finetuning):"
echo "1. Find your Stage 1 checkpoint:"
echo "   ls -lh outputs/*/model_200000.pth"
echo ""
echo "2. Edit configs/experiment/lpips_custom_6view.yaml"
echo "   Set: pretrained_ckpt: 'outputs/YYYY-MM-DD/HH-MM-SS/model_200000.pth'"
echo ""
echo "3. Run Stage 2:"
echo "   python train_network.py +dataset=custom_6view cam_embd=pose_pos +experiment=lpips_custom_6view"
echo ""
echo "========================================================================"
