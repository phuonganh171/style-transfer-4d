import os
import cv2
import torch
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, ZoeDepthForDepthEstimation

# --- CONFIGURATION ---
input_folder = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/3dv/exp/nv3d_3dv_only_color_cook_spinach_wall/imgs_path_all"       # Folder containing RGB images
output_depth_folder = "zoe_video/depth_frames"   # Folder for raw depth images
output_video = "zoe_video/depth_output.avi"      # Output video filename
fps = 30

# --- SETUP MODEL ---
print("Loading ZoeDepth model...")
checkpoint = "Intel/zoedepth-nyu-kitti"
processor = AutoImageProcessor.from_pretrained(checkpoint)
model = ZoeDepthForDepthEstimation.from_pretrained(checkpoint)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model loaded on {device}")

# Create output folder
os.makedirs(output_depth_folder, exist_ok=True)

def get_raw_depth(image_path):
    # 1. Load Image
    original_image = Image.open(image_path).convert("RGB")
    
    # 2. Process (The processor resizes image to model's internal size here)
    inputs = processor(images=original_image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    # 3. GET RAW OUTPUT (No post-process resizing)
    # The model output is usually shape (1, Height, Width)
    predicted_depth = outputs.predicted_depth
    
    # 4. Normalize to 0-255 (Grayscale)
    depth_min = predicted_depth.min()
    depth_max = predicted_depth.max()
    depth_normalized = (predicted_depth - depth_min) / (depth_max - depth_min)
    
    # Convert to numpy uint8
    depth_numpy = (depth_normalized * 255).byte().cpu().numpy().squeeze()
    
    # 5. Convert to BGR (for Video Writer compatibility)
    # Even though it's gray, we need 3 channels for the video file
    depth_bgr = cv2.cvtColor(depth_numpy, cv2.COLOR_GRAY2BGR)
    
    return depth_bgr

# --- MAIN LOOP ---
valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
image_files = sorted([
    f for f in os.listdir(input_folder) 
    if f.lower().endswith(valid_extensions)
])

if not image_files:
    print("No images found!")
    exit()

print(f"Processing {len(image_files)} images...")

# --- INIT VIDEO WRITER ---
# We process the first frame OUTSIDE the loop to check the model's output size
# (The size depends on the model, usually around 384x512)
first_frame_path = os.path.join(input_folder, image_files[0])
first_depth_frame = get_raw_depth(first_frame_path)
height, width, _ = first_depth_frame.shape

print(f"Model internal resolution: {width}x{height}")

fourcc = cv2.VideoWriter_fourcc(*'MJPG') 
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Write the first frame we already processed
video.write(first_depth_frame)
cv2.imwrite(os.path.join(output_depth_folder, f"raw_{image_files[0]}"), first_depth_frame)

# --- PROCESS REMAINING FRAMES ---
for i, filename in enumerate(image_files[1:]): # Skip first one (already done)
    img_path = os.path.join(input_folder, filename)
    
    try:
        depth_frame = get_raw_depth(img_path)
        
        # Ensure the frame matches the video size (Model size is usually constant, but just in case)
        if depth_frame.shape[:2] != (height, width):
            depth_frame = cv2.resize(depth_frame, (width, height))

        # Save individual frame
        save_path = os.path.join(output_depth_folder, f"raw_{filename}")
        cv2.imwrite(save_path, depth_frame)
        
        # Write to video
        video.write(depth_frame)
        
        print(f"[{i+2}/{len(image_files)}] Saved: {save_path}")
        
    except Exception as e:
        print(f"Error processing {filename}: {e}")

video.release()
print(f"Done! Raw video saved as {output_video}")