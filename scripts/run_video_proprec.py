# extract the frames in .mp4 video file to a folder with a specific frame rate and resolution
import argparse
import os
import sys
from pathlib import Path

import cv2

def extract_frames(video_path: str, output_dir: str, frame_rate: float = 30.0, resolution: int = 504, patch_size=14):
    """
    video_path: path to the input video file
    output_dir: path to the output directory
    frame_rate: target frame rate (frames per second) for extraction
    resolution: target width for resizing (height will be scaled proportionally)
    patch_size: patch_size must divide the resolution
    """
    # assert resolution % patch_size == 0, "patch_size must divide the resolution"

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Open the video file
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        sys.exit(1)

    # Get video properties
    fps_original = cap.get(cv2.CAP_PROP_FPS)
    frame_count_original = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_original = frame_count_original / fps_original
    
    print(f"Extracting frames from {video_path}")
    print(f"Original FPS: {fps_original:.2f}")
    print(f"Original frame count: {frame_count_original}")
    print(f"Original duration: {duration_original:.2f} seconds")
    print(f"Target frame rate: {frame_rate} fps")
    print(f"Target resolution width: {resolution}")

    # Calculate how many frames we should extract based on target frame rate
    target_frame_count = int(duration_original * frame_rate)
    print(f"Target frame count (to maintain duration): {target_frame_count}")
    print(f"New duration (should be same): {duration_original:.2f} seconds")

    # Calculate frame interval (which frames to extract from original)
    if frame_rate <= fps_original:
        # Downsampling: skip some frames
        frame_interval = int(fps_original / frame_rate)
        print(f"Frame interval (extract every {frame_interval} frames)")
    else:
        # Upsampling: cannot create new frames, so we use the original fps
        print(f"Warning: Requested frame rate {frame_rate} > original FPS {fps_original}")
        print(f"Using original FPS {fps_original} for extraction")
        frame_rate = fps_original
        frame_interval = 1

    # Get original resolution and calculate new resolution while keeping aspect ratio
    width_original = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height_original = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width_original >= height_original:
        new_width = resolution
        new_height = int(new_width * (height_original / width_original))
    else:
        new_height = resolution
        new_width = int(new_height * (width_original / height_original))

    def nearest_multiple(x: int, p: int) -> int:
        down = (x // p) * p
        up = down + p
        return up if abs(up - x) <= abs(x - down) else down

    new_width = max(1, nearest_multiple(new_width, patch_size))
    new_height = max(1, nearest_multiple(new_height, patch_size))
    
    print(f"Original resolution: {width_original} x {height_original}")
    print(f"New resolution: {new_width} x {new_height}")

    # Extract frames at target frame rate
    frame_idx = 0
    extracted_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Only extract frames at the target frame rate
        if frame_idx % frame_interval == 0:
            # Resize frame to target resolution
            frame_resized = cv2.resize(frame, (new_width, new_height))
            
            # Save frame
            frame_path = output_dir / f"{extracted_count:04d}.jpg"
            cv2.imwrite(str(frame_path), frame_resized)
            
            extracted_count += 1
            print(f"Extracted frame {extracted_count}/{target_frame_count} (original frame {frame_idx}) to {frame_path}")
        
        frame_idx += 1
        
        # Optional: early stop if we've extracted enough frames
        if extracted_count >= target_frame_count:
            print(f"Reached target frame count: {target_frame_count}")
            break
    
    # Release the video capture object
    cap.release()
    
    # Summary
    actual_frame_count = extracted_count
    print("\n" + "="*50)
    print("EXTRACTION SUMMARY")
    print("="*50)
    print(f"Original video: {video_path.name}")
    print(f"Original duration: {duration_original:.2f} seconds")
    print(f"Original FPS: {fps_original:.2f}")
    print(f"Original frame count: {frame_count_original}")
    print(f"Target frame rate: {frame_rate} fps")
    print(f"Target frame count: {target_frame_count}")
    print(f"Actual extracted frames: {actual_frame_count}")
    print(f"Output directory: {output_dir}")
    print(f"Output resolution: {new_width} x {new_height}")
    
    if actual_frame_count < target_frame_count:
        print(f"Note: Extracted {actual_frame_count} frames instead of {target_frame_count}")
        print(f"      This may happen due to rounding or video length")
    
    print(f"Finished extracting frames to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Extract frames from a video file at a specific frame rate")
    parser.add_argument("--video_path", type=str, required=True, help="Path to the input video file")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output directory")
    parser.add_argument("--frame_rate", type=float, default=5.0, help="Target frame rate for extraction (frames per second)")
    parser.add_argument("--resolution", type=int, default=504, help="Target width for resizing (height will be scaled proportionally)")
    args = parser.parse_args()

    extract_frames(args.video_path, args.output_dir, args.frame_rate, args.resolution)  

if __name__ == "__main__":
    main()