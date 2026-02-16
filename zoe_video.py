import os
import cv2
import torch
import numpy as np
from PIL import Image

# --- CONFIGURATION ---
input_folder = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/3dv/exp/nv3d_3dv_only_color_cook_spinach_wall/imgs_path_all"       # Folder with RGB images
output_depth_folder = "zoe_video/depth_frames"   # Folder to save depth images
output_video = "zoe_video/depth_output_all.avi"      # Output video filename
fps = 30                                   # Playback speed
processing_width = 512                     # Input resolution (keep small for sharpness)

# --- 1. SETUP DEVICE & MODEL ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading ZoeDepth model on {device}...")

# --- YOUR CODE SNIPPET START ---
torch.hub.help("intel-isl/MiDaS", "DPT_BEiT_L_384", force_reload=True)
repo = "isl-org/ZoeDepth"
model_zoe_n = torch.hub.load(repo, "ZoeD_N", pretrained=True)
zoe = model_zoe_n.to(device)
# --- YOUR CODE SNIPPET END ---

# Create output folder if it doesn't exist
os.makedirs(output_depth_folder, exist_ok=True)

# --- 2. PROCESSING FUNCTION ---
# def get_raw_depth(image_path, target_width):
#     # Load and calculate new height to maintain aspect ratio
#     original_pil = Image.open(image_path).convert("RGB")
#     aspect_ratio = original_pil.height / original_pil.width
#     target_height = int(target_width * aspect_ratio)
    
#     # Resize input down (High quality downsampling)
#     small_pil = original_pil.resize((target_width, target_height), Image.Resampling.LANCZOS)
    
#     # Inference
#     depth_numpy = zoe.infer_pil(small_pil)
    
#     # Normalize (Metric -> 0-255 Grayscale)
#     depth_min = depth_numpy.min()
#     depth_max = depth_numpy.max()
#     depth_normalized = (depth_numpy - depth_min) / (depth_max - depth_min)
#     depth_uint8 = (depth_normalized * 255).astype(np.uint8)
    
#     # Convert to BGR for OpenCV
#     depth_bgr = cv2.cvtColor(depth_uint8, cv2.COLOR_GRAY2BGR)
    
#     return depth_bgr

# --- 3. MAIN LOOP ---
valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
image_files = sorted([
    f for f in os.listdir(input_folder) 
    if f.lower().endswith(valid_extensions)
])

if not image_files:
    print("No images found!")
    exit()

print("Pass 1: Computing global depth range...")

global_min = float("inf")
global_max = float("-inf")

with torch.no_grad():
    for filename in image_files:
        img_path = os.path.join(input_folder, filename)

        pil = Image.open(img_path).convert("RGB")
        aspect = pil.height / pil.width
        target_height = int(processing_width * aspect)
        pil = pil.resize((processing_width, target_height), Image.Resampling.LANCZOS)

        depth = zoe.infer_pil(pil)

        global_min = min(global_min, depth.min())
        global_max = max(global_max, depth.max())

print(f"Global depth range: {global_min:.6f} → {global_max:.6f}")

# =================================================
# DEPTH FUNCTION (GLOBAL NORMALIZATION)
# =================================================
def get_global_normalized_depth(image_path):
    pil = Image.open(image_path).convert("RGB")
    aspect = pil.height / pil.width
    target_height = int(processing_width * aspect)
    pil = pil.resize((processing_width, target_height), Image.Resampling.LANCZOS)

    with torch.no_grad():
        depth = zoe.infer_pil(pil)

    depth_norm = (depth - global_min) / (global_max - global_min)
    depth_norm = np.clip(depth_norm, 0.0, 1.0)

    depth_uint8 = (depth_norm * 255).astype(np.uint8)
    depth_bgr = cv2.cvtColor(depth_uint8, cv2.COLOR_GRAY2BGR)

    return depth_bgr

# =================================================
# PASS 2 — WRITE FRAMES + VIDEO
# =================================================
print("Pass 2: Generating depth frames and video...")

first_path = os.path.join(input_folder, image_files[0])
first_frame = get_global_normalized_depth(first_path)
h, w, _ = first_frame.shape

fourcc = cv2.VideoWriter_fourcc(*"MJPG")
video = cv2.VideoWriter(output_video, fourcc, fps, (w, h))

video.write(first_frame)
cv2.imwrite(
    os.path.join(output_depth_folder, f"depth_{image_files[0]}"),
    first_frame
)
for i, filename in enumerate(image_files[1:], start=2):
    img_path = os.path.join(input_folder, filename)

    try:
        depth_frame = get_global_normalized_depth(img_path)

        save_path = os.path.join(output_depth_folder, f"depth_{filename}")
        cv2.imwrite(save_path, depth_frame)
        video.write(depth_frame)

        print(f"[{i}/{len(image_files)}] Saved {save_path}")

    except Exception as e:
        print(f"Error processing {filename}: {e}")

video.release()

print("\nDONE")
print(f"Depth frames: {output_depth_folder}")
print(f"Video: {output_video}")