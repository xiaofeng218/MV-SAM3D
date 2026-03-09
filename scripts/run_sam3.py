import torch
import sys
from pathlib import Path
import argparse
import glob
import os
import numpy as np
import pickle

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # MV-SAM3D root
SAM3_ROOT = PROJECT_ROOT / "third_party" / "sam3"


if not SAM3_ROOT.exists():
    raise FileNotFoundError(
        f"SAM3 not found at {SAM3_ROOT}. "
        f"Please ensure SAM3 is installed as a sibling directory to MV-SAM3D:\n"
        f"  parent_dir/\n"
        f"  ├── MV-SAM3D/\n"
        f"  └── sam3/"
    )

sys.path.insert(0, str(SAM3_ROOT))

SAM3_CHECKPOINT = str(SAM3_ROOT / "checkpoint/sam3.pt")
SAM3_BPE_PATH = str(SAM3_ROOT / "sam3/assets/bpe_simple_vocab_16e6.txt.gz")

from PIL import Image
from sam3.model_builder import build_sam3_image_model, build_sam3_video_predictor, build_sam3_video_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import (
    load_frame,
    prepare_masks_for_visualization,
    visualize_formatted_frame_output,
)

import matplotlib.pyplot as plt
# font size for axes titles
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["figure.titlesize"] = 12

def propagate_in_video(predictor, session_id):
    # we will just propagate from frame 0 to the end of the video
    outputs_per_frame = {}
    for response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        outputs_per_frame[response["frame_index"]] = response["outputs"]

    return outputs_per_frame

def load_video_frames(input_path: str):
    """Load all frames from a video folder."""
    # load "video_frames_for_vis" for visualization purposes (they are not used by the model)
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.webp', '*.bmp']
    video_frames_for_save = []
    for ext in image_extensions:
        video_frames_for_save.extend(glob.glob(os.path.join(input_path, ext)))
    try:
        # integer sort instead of string sort (so that e.g. "2.jpg" is before "11.jpg")
        video_frames_for_save.sort(
            key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
        )
    except ValueError:
        # fallback to lexicographic sort if the format is not "<frame_index>.jpg"
        video_frames_for_save.sort()
    return video_frames_for_save

def run_sam3(
        input_path: str,
        text_prompt: str,
        output_dir: str,
        box_prompt_dir: str = None,
    ):
    """
    input_path: path to the input image or image folder
    text_prompt: text prompt for SAM3
    output_dir: path to the output directory
    box_prompt_dir: directory containing pkl files with bounding boxes for each frame
    result save structure:
    output_dir/
        ├── 1.png
        ├── 1_mask.png
        ├── 2.png
        ├── 2_mask.png
        └── ...
    """

    if not text_prompt and not box_prompt_dir:
        print("Neither text_prompt nor box_prompt_dir was provided. Exiting without performing any operations.")
        return

    if box_prompt_dir:
        if not Path(box_prompt_dir).is_dir():
            print(f"Error: Box prompt directory '{box_prompt_dir}' does not exist or is not a directory. Exiting without performing any operations.")
            return

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    image_extensions = ['.png', '.jpg', '.jpeg', '.webp', '.bmp']
    frames_for_save = []
    
    # Check if input is a single image
    if any([input_path.endswith(ext) for ext in image_extensions]):
        if box_prompt_dir is not None:
             raise ValueError("Box prompt directory is only supported for video/image folder input.")
             
        # Process image folder
        # Collect input images
        image = Image.open(input_path)
        frames_for_save.append(image)
        width, height = image.size
        model = build_sam3_image_model(checkpoint_path=SAM3_CHECKPOINT, bpe_path=SAM3_BPE_PATH)
        processor = Sam3Processor(model, confidence_threshold=0.2)
        inference_state = processor.set_image(image)   
        processor.reset_all_prompts(inference_state)
        output = processor.set_text_prompt(state=inference_state, prompt=text_prompt)
        # Get the masks
        masks = output["masks"].cpu().numpy()
        if masks.shape[0] == 0:
            raise ValueError(f"No mask found for image {input_path} with prompt {text_prompt}")
        frame_name = os.path.basename(input_path).split(".")[0]
        image = np.array(image)
        masks = masks[0,0]
        # save as rgba image
        rgba_image = np.zeros((height, width, 4), dtype=np.uint8)
        rgba_image[..., 0:3] = image
        rgba_image[..., 3] = masks * 255
        rgba_image = Image.fromarray(rgba_image)
        rgba_image.save(output_path / f"{frame_name}_mask.png")
        
    elif Path(input_path).is_dir():
        video_frames_for_save = load_video_frames(input_path)
        
        if box_prompt_dir:
            sam3_model = build_sam3_video_model(checkpoint_path=SAM3_CHECKPOINT, bpe_path=SAM3_BPE_PATH)
            predictor = sam3_model.tracker
            predictor.backbone = sam3_model.detector.backbone
            inference_state = predictor.init_state(video_path=input_path)

            start_frame_idx = -1
            
            # Find the first valid frame
            for i, frame_path in enumerate(video_frames_for_save):
                frame_name = os.path.basename(frame_path).split(".")[0]
                pkl_path = os.path.join(box_prompt_dir, f"{frame_name}.pkl")
                
                if not os.path.exists(pkl_path):
                    continue

                with open(pkl_path, "rb") as f:
                    data = pickle.load(f)
                
                # Check validity
                bbox_valid = data.get("valid", 0)
                if hasattr(bbox_valid, "item"):
                    bbox_valid = bbox_valid.item()
                
                if not bool(bbox_valid):
                    continue
                else:
                    # Valid box found
                    start_frame_idx = i
                    bbox = data.get("boundingbox", data.get("bbox"))
                    if isinstance(bbox, torch.Tensor):
                        bbox = bbox.tolist()
                    if isinstance(bbox[0], list): 
                        bbox = bbox[0]
                    
                    # Convert normalized bbox [x, y, w, h] to normalized [x1, y1, x2, y2]
                    x, y, w, h = bbox
                    x1 = x
                    y1 = y
                    x2 = x + w
                    y2 = y + h
                    bbox_norm = np.array([x1, y1, x2, y2], dtype=np.float32)
                    
                    print(f"Adding prompt to frame {i} with bbox: {bbox_norm}")
                    
                    predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=i,
                        obj_id=1,
                        box=bbox_norm,
                        rel_coordinates=True
                    )
                    break
            
            if start_frame_idx == -1:
                print("No valid bounding boxes found in the entire sequence.")
                return

            # Propagate and Save
            print("Propagating and saving masks...")
            masks_per_frame = {}
            
            # Forward
            for frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores in predictor.propagate_in_video(
                inference_state=inference_state,
                start_frame_idx=start_frame_idx,
                max_frame_num_to_track=None,
                reverse=False,
                propagate_preflight=True
            ):
                 masks_per_frame[frame_idx] = video_res_masks

            # Backward
            if start_frame_idx > 0:
                 for frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores in predictor.propagate_in_video(
                    inference_state=inference_state,
                    start_frame_idx=start_frame_idx,
                    max_frame_num_to_track=None,
                    reverse=True
                ):
                     masks_per_frame[frame_idx] = video_res_masks

            # Save
            for i, frame_path in enumerate(video_frames_for_save):
                frame_name = os.path.basename(frame_path).split(".")[0]
                frame = Image.open(frame_path)
                frame_np = np.array(frame)
                
                if i in masks_per_frame:
                    masks = masks_per_frame[i]
                    if masks is not None and masks.shape[0] > 0:
                         # Use mask for obj 1 (idx 0)
                         mask = masks[0, 0] # score map
                         mask_binary = (mask > 0.0).cpu().numpy().astype(np.uint8)
                         
                         height, width = frame_np.shape[:2]
                         rgba_image = np.zeros((height, width, 4), dtype=np.uint8)
                         rgba_image[..., 0:3] = frame_np
                         rgba_image[..., 3] = mask_binary * 255
                    else:
                        height, width = frame_np.shape[:2]
                        rgba_image = np.zeros((height, width, 4), dtype=np.uint8)
                        rgba_image[..., 0:3] = frame_np
                        rgba_image[..., 3] = 0
                else:
                    height, width = frame_np.shape[:2]
                    rgba_image = np.zeros((height, width, 4), dtype=np.uint8)
                    rgba_image[..., 0:3] = frame_np
                    rgba_image[..., 3] = 0
                    
                Image.fromarray(rgba_image).save(output_path / f"{frame_name}_mask.png")

        else:
            # Process video or image folder
            video_predictor = build_sam3_video_predictor(checkpoint_path=SAM3_CHECKPOINT, bpe_path=SAM3_BPE_PATH)
            response = video_predictor.handle_request(
                request=dict(
                    type="start_session",
                    resource_path=input_path,
                )
            )
            session_id = response["session_id"]
            # Text prompt mode (original logic)
            response = video_predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=0, # Arbitrary frame index
                    text=text_prompt,
                )
            )
            output = response["outputs"]

            # now we propagate the outputs from frame 0 to the end of the video and collect all outputs
            outputs_per_frame = propagate_in_video(video_predictor, session_id) 

            H, W = None, None
            for i, frame_path in enumerate(video_frames_for_save):
                frame_name = os.path.basename(frame_path).split(".")[0]
                frame = Image.open(frame_path)
                frame = np.array(frame)
                if i in outputs_per_frame:
                    masks = outputs_per_frame[i]["out_binary_masks"]
                    # save the first object mask
                    if masks.shape[0] == 0:
                        raise ValueError(f"No mask found for frame {i} with prompt {text_prompt}")
                    masks = masks[0]
                    H, W = masks.shape

                    # save as rgba image
                    height, width = frame.shape[:2]
                    rgba_image = np.zeros((height, width, 4), dtype=np.uint8)
                    rgba_image[..., 0:3] = frame
                    rgba_image[..., 3] = masks * 255
                    rgba_image = Image.fromarray(rgba_image)
                    rgba_image.save(output_path / f"{frame_name}_mask.png")
                else:
                    print(f"No mask found for frame {i} with prompt {text_prompt}")

            print(f"Output SAM MASK: H={H}, W={W}")

    else:
        raise ValueError(f"Input path {input_path} is neither an image nor a directory of images.")


def main():
    parser = argparse.ArgumentParser(description="Run SAM3 on an image or video")
    parser.add_argument("--input_path", type=str, help="Path to the input image or image folder")
    parser.add_argument("--text_prompt", type=str, default=None, help="Text prompt for SAM3 (Optional)")
    parser.add_argument("--box_prompt_dir", type=str, default=None, help="Directory containing pkl files with bounding boxes for each frame. If set, text_prompt is ignored for video. (Optional)")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to output directory")
    args = parser.parse_args()

    run_sam3(args.input_path, args.text_prompt, args.output_dir, args.box_prompt_dir)    

if __name__ == "__main__":
    main()
