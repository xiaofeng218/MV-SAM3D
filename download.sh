TAG=hf
hf download \
  --repo-type model \
  --local-dir checkpoints/${TAG}-download \
  --max-workers 1 \
  facebook/sam-3d-objects
# 如果访问被拒绝可以使用modelscope下载
pip install modelscope
modelscope download --model facebook/sam-3d-objects

# run
python run_inference_weighted.py \
    --input_path ./data/example \
    --mask_prompt stuffed_toy \
    --image_names 1,2,3,4 \
    --visualize_weights \
    --attention_layers 20
    # --save_attention \

python run_inference_weighted.py \
    --input_path ./data/cup \
    --mask_prompt masks \
    --image_names 0 \

python run_inference_weighted.py \
    --input_pat ./data/example \
    --mask_prompt stuffed_toy \
    --image_names 1,2 \
    --visualize_weights 

# visualize
python scripts/visualize.py --glb_path visualization/masks_0000_0020_weighted_a30_20251216_132840/overlay.glb

# extract frames from video
python scripts/run_video_proprec.py --video_path examples/protein.mp4 --output_dir data/protein/images --frame_rate 4
python scripts/run_sam3.py --input_path ./data/protein/images --text_prompt "A Food Packaging Box" --output_dir ./data/protein/masks
python scripts/run_da3.py --image_dir ./data/protein/images --output_dir ./data/protein/depth

# visualize
python scripts/visualize.py --glb_path ./data/protein/depth/scene.glb

python run_inference_weighted.py \
    --input_path ./data/protein \
    --mask_prompt masks \
    --visualize_weights \
    --da3_output data/protein/depth/da3_output.npz \
    --overlay_pointmap \
    --image_names 0000,0022,0023,0049,0041,0060,0076,0079,0081,0099

python scripts/run_sam3.py --input_path data/cup/images/0.png --text_prompt "A blue cylinder" --output_dir ./data/cup/masks

python scripts/run_video_proprec.py --video_path examples/mug.mp4 --output_dir data/mug/images --frame_rate 30
python scripts/run_sam3.py --input_path ./data/mug/images --text_prompt "A Blue Mug" --output_dir ./data/mug/masks
python scripts/run_da3.py --image_dir ./data/mug/images --output_dir ./data/mug/depth
python run_inference_weighted.py \
    --input_path ./data/mug \
    --mask_prompt masks \
    --visualize_weights \
    --da3_output data/mug/depth/da3_output.npz \
    --overlay_pointmap \

python scripts/run_video_proprec.py --video_path examples/backpack.mp4 --output_dir data/backpack/images --frame_rate 30
python scripts/run_sam3.py --input_path ./data/backpack/images --text_prompt "A backpack" --output_dir ./data/backpack/masks
python scripts/run_da3.py --image_dir ./data/backpack/images --output_dir ./data/backpack/depth
python scripts/run_haptic.py input_dir=data/backpack
python scripts/run_sam3.py --input_path ./data/teapot/images --box_prompt_dir ./data/teapot/hand_pose/images_right --text_prompt "Right Hand" --output_dir ./data/teapot/right_hand_masks
python run_inference_weighted.py \
    --input_path ./data/backpack \
    --mask_prompt masks \
    --visualize_weights \
    --da3_output data/backpack/depth/da3_output.npz \
    --overlay_pointmap \
    --image_names 0000,0045,0054,0057,0068,0075,0083

python run_inference_embodied.py \
    --input_path ./data/teapot \
    --mask_prompt masks \
    --da3_output data/teapot/depth/da3_output.npz \

python run_inference_embodied.py \
    --input_path ./data/duck \
    --mask_prompt masks \
    --da3_output ./data/duck/depth/da3_output.npz\
    --hand_pose_path ./data/duck/hand_pose

