import os
import shutil
import subprocess
from PIL import Image
import numpy as np
import torch
from torchvision.transforms import ToTensor
import argparse
import json

zoe = None
""" # Zoe Model
torch.hub.help("intel-isl/MiDaS", "DPT_BEiT_L_384", force_reload=True)
repo = "isl-org/ZoeDepth"
# Zoe_N
zoe = torch.hub.load(repo, "ZoeD_N", pretrained=True) """


def copy_images(image_list, src_folder, dest_folder):
    """Copies specified images to a new folder."""
  
    if os.path.exists(dest_folder):
        shutil.rmtree(dest_folder)
    os.makedirs(dest_folder)
    
    for img in image_list:
        shutil.copy(os.path.join(src_folder, img), os.path.join(dest_folder, img))

def extract_rgb_and_depth(image_folder, rgb_folder, depth_folder=None):
    os.makedirs(rgb_folder, exist_ok=True)
    if depth_folder:
        os.makedirs(depth_folder, exist_ok=True)

    for filename in os.listdir(image_folder):
        if filename.lower().endswith((".jpg", ".png", ".jpeg")):
            image_path = os.path.join(image_folder, filename)
            img = Image.open(image_path).convert("RGB")
            width, height = img.size

            rgb = img.crop((0, 0, width // 2, height))
            rgb.save(os.path.join(rgb_folder, filename))

            if depth_folder:
                depth = img.crop((width // 2, 0, width, height))
                depth.save(os.path.join(depth_folder, filename))

def estimate_depth_with_zoe(image_path, output_path):
    """Estimates the depth map of an image using ZoeDepth and saves it."""
    model = zoe.build_model()
    model.eval()
    image = Image.open(image_path).convert("RGB")
    image_tensor = ToTensor()(image).unsqueeze(0)
    
    with torch.no_grad():
        depth_map = model(image_tensor)
    
    model.save_raw_16bit(output_path, depth_map.squeeze().cpu().numpy())

def convert_to_grayscale(image_folder, output_folder):
    """Converts images to 3-channel grayscale and saves them to a new folder."""
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder)

    for img_name in os.listdir(image_folder):
        img_path = os.path.join(image_folder, img_name)
        
        if img_name.lower().endswith(('png', 'jpg', 'jpeg')):
            # Convert to grayscale
            img = Image.open(img_path).convert("L")

            # Convert back to 3-channel grayscale
            img = img.convert("RGB")

            # Save the new image
            img.save(os.path.join(output_folder, img_name))

def convert_single_image_to_grayscale(image_path, output_folder):
    """Converts a single image to grayscale and saves it to a new folder."""
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder)
    
    img = Image.open(image_path).convert("L")
    img = img.convert("RGB")
    img.save(os.path.join(output_folder, os.path.basename(image_path)))


def multi_and_rename_style_imgs(target_folder):
    # Get the first JPG or PNG file in the folder
    image_files = [f for f in os.listdir(target_folder) if f.lower().endswith((".jpg", ".png"))]

    if not image_files:
        print("No JPG or PNG file found in the folder.")
        return

    source_image = os.path.join(target_folder, image_files[0])  # Use the first image found

    # Convert PNG to JPG if needed
    if source_image.lower().endswith(".png"):
        img = Image.open(source_image).convert("RGB")  # Convert to RGB mode
        jpg_path = os.path.join(target_folder, "converted.jpg")
        img.save(jpg_path, "JPEG")  # Save as JPG
        os.remove(source_image)  # Delete the original PNG file
        print(f"Converted {source_image} to JPG and deleted the original PNG file.")
        source_image = jpg_path  # Use the converted JPG file

    # Create 120 copies with renamed files
    for i in range(120):
        new_filename = os.path.join(target_folder, f"{i:03}.jpg")  # 000.jpg to 119.jpg
        shutil.copy(source_image, new_filename)

    print("120 image copies created successfully!")

        
def convert_and_rename_imgs(folder_path):
    # Collect all image files that match the pattern (e.g., test000.png)
    image_files = sorted(
        [f for f in os.listdir(folder_path) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    )

    # Make sure we only take the first 120 images
    image_files = image_files[:120]

    for i, filename in enumerate(image_files):
        input_path = os.path.join(folder_path, filename)
        output_path = os.path.join(folder_path, f"{i:03d}.jpg")

        with Image.open(input_path) as img:
            rgb_img = img.convert("RGB")
            rgb_img.save(output_path, "JPEG", quality=95)

        # Optionally delete original file
        if filename != f"{i:03d}.jpg":
            os.remove(input_path)

    print("Conversion and renaming completed successfully!")
    
def duplicate_and_rename_style_image(style_image_path, output_folder, count=120):
    os.makedirs(output_folder, exist_ok=True)
    style_image = Image.open(style_image_path).convert("RGB")
    
    for i in range(count):
        filename = f"{i:03d}.jpg"
        style_image.save(os.path.join(output_folder, filename))    
    
def run_sifid(style, render):
    # Define the command
    command = ["python", "SinGAN/SIFID/sifid_score.py", "--path2real", style, "--path2fake", render]

    # Run the command and capture the output
    result = subprocess.run(command, capture_output=True, text=True)

    # Get the last line of the output
    output_lines = result.stdout.strip().split("\n")
    last_line = output_lines[-1] if output_lines else "No output received"

    return last_line
          

def main(image_folder, style_image_path, temp_folder, output_dir):
    rgb_folder = os.path.join(temp_folder, "rgb")
    rgb_style_folder = os.path.join(temp_folder, "rgb_style")

    # Clean temp folders
    if os.path.exists(temp_folder):
        shutil.rmtree(temp_folder)
    os.makedirs(rgb_folder)
    os.makedirs(rgb_style_folder)

    # Copy style image
    if style_image_path:
        duplicate_and_rename_style_image(style_image_path, rgb_style_folder)

    # Extract RGB images from composite image
    extract_rgb_and_depth(image_folder, rgb_folder, None)  # Only extract RGB

    # Convert and rename images
    convert_and_rename_imgs(rgb_folder)

    # Compute SIFID
    sifid_score = run_sifid(rgb_style_folder, rgb_folder)

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    result = {
        "style_image": style_image_path,
        "img_folder": image_folder,
        "sifid_rgb": sifid_score
    }

    img_folder_parent = os.path.basename(os.path.dirname(args.img_folder))  # jumpingjacks_refnpr_pearl
    img_folder_leaf = os.path.basename(os.path.dirname(os.path.dirname(args.img_folder)))  # imgs_path_all
   

    # Construct result filename
    result_filename = f"{img_folder_parent}_{img_folder_leaf}.json"
    result_path = os.path.join(args.output_dir, result_filename)

    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"SIFID score saved to {result_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute SIFID score between a style image and a folder of images.")
    parser.add_argument("--img_folder", type=str, required=True, help="Path to image folder containing composite RGBD images")
    parser.add_argument("--style_image", type=str, required=True, help="Path to the style image")
    parser.add_argument("--temp_folder", type=str, default="temp_sifid", help="Temporary folder to use for intermediate results")
    parser.add_argument("--output_dir", type=str, required=True, help="Where to save the output JSON results")

    args = parser.parse_args()
    main(args.img_folder, args.style_image, args.temp_folder, args.output_dir)