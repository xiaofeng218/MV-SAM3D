#!/bin/bash

# ==========================================
# 变量设置
# ==========================================
PROJECT_NAME="protein"
TEXT_PROMPT="A box"

# 基础路径定义 (基于项目名自动推导)
VIDEO_PATH="examples/${PROJECT_NAME}.mp4"
DATA_DIR="./data/${PROJECT_NAME}"
IMAGE_DIR="${DATA_DIR}/images"
MASK_DIR="${DATA_DIR}/masks"
DEPTH_DIR="${DATA_DIR}/depth"
DA3_NPZ="${DEPTH_DIR}/da3_output.npz"
HAND_POSE="${DATA_DIR}/hand_pose"
RIGHT_HAND_POSES_DIR="${HAND_POSE}/images_right"
RIGHT_HAND_MASK_DIR="${HAND_POSE}/right_hand_masks"
LEFT_HAND_POSES_DIR="${HAND_POSE}/images_left"
LEFT_HAND_MASK_DIR="${HAND_POSE}/left_hand_masks"


# ==========================================
# 执行流程
# ==========================================

echo "Step 1: 提取视频帧..."
python scripts/run_video_proprec.py \
    --video_path "$VIDEO_PATH" \
    --output_dir "$IMAGE_DIR" \
    --frame_rate 4


echo "Step 2: 运行 SAM3 进行分割..."
python scripts/run_sam3.py \
    --input_path "$IMAGE_DIR" \
    --text_prompt "$TEXT_PROMPT" \
    --output_dir "$MASK_DIR"

echo "Step 3: 运行 DA3 进行深度估计..."
python scripts/run_da3.py \
    --image_dir "$IMAGE_DIR" \
    --output_dir "$DEPTH_DIR" \
    --export_glb 

echo "Step 2: 进行手部位姿检测和mask提取"
python scripts/run_haptic.py \
    input_dir=$DATA_DIR

python scripts/run_sam3.py \
    --input_path $IMAGE_DIR \
    --box_prompt_dir  $RIGHT_HAND_POSES_DIR \
    --text_prompt "Right Hand" \
    --output_dir $RIGHT_HAND_MASK_DIR

python scripts/run_sam3.py \
    --input_path $IMAGE_DIR \
    --box_prompt_dir $LEFT_HAND_POSES_DIR \
    --text_prompt "Left Hand" \
    --output_dir $LEFT_HAND_MASK_DIR

echo "Step 4: 运行加权推理与可视化..."
python run_inference_embodied.py \
    --input_path "$DATA_DIR" \
    --mask_prompt masks \
    --da3_output "$DA3_NPZ" \
    --hand_pose_path "$HAND_POSE"

echo "所有任务已完成！"

