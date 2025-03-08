import os
import shutil
import subprocess
from PIL import Image
import numpy as np
import torch
from torchvision.transforms import ToTensor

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

def extract_rgb_and_depth(image_folder, rgb_folder, depth_folder):
    """Extracts RGB and Depth images by splitting them in half."""
    if os.path.exists(rgb_folder):
        shutil.rmtree(rgb_folder)
    os.makedirs(rgb_folder)
    
    if os.path.exists(depth_folder):
        shutil.rmtree(depth_folder)
    os.makedirs(depth_folder)
    
    for img_name in os.listdir(image_folder):
        img_path = os.path.join(image_folder, img_name)
        if img_name.lower().endswith(('png', 'jpg', 'jpeg')):
            img = Image.open(img_path)
            width, height = img.size
            rgb_img = img.crop((0, 0, width // 2, height))
            depth_img = img.crop((width // 2, 0, width, height))
            rgb_img.save(os.path.join(rgb_folder, img_name))
            depth_img.save(os.path.join(depth_folder, img_name))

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
    # Loop through files and convert PNG to JPG
    for i in range(120):
        old_name = os.path.join(folder_path, f"{i:03}.png")  # test000.png to test119.png
        new_name = os.path.join(folder_path, f"{i:03}.jpg")  # 000.jpg to 119.jpg

        # Convert PNG to JPG
        if os.path.exists(old_name):
            img = Image.open(old_name)
            rgb_img = img.convert("RGB")  # Convert to RGB (JPEG does not support transparency)
            rgb_img.save(new_name, "JPEG", quality=95)  # Save as JPG with good quality
            os.remove(old_name)  # Remove old PNG file
    
    print("Conversion and renaming completed successfully!")
    
def run_sifid(style, render):
    # Define the command
    command = ["python", "SinGAN/SIFID/sifid_score.py", "--path2real", style, "--path2fake", render]

    # Run the command and capture the output
    result = subprocess.run(command, capture_output=True, text=True)

    # Get the last line of the output
    output_lines = result.stdout.strip().split("\n")
    last_line = output_lines[-1] if output_lines else "No output received"

    return last_line
          

def main(image_folder, style_image_path, style_gray_depth_path, image_list, temp_folder):
    rgb_folder = os.path.join(temp_folder, "rgb")
    depth_folder = os.path.join(temp_folder, "depth")
    gray_folder = os.path.join(temp_folder, "gray")
    gray_style_folder = os.path.join(temp_folder, "gray_style")
    gray_depth_folder = os.path.join(temp_folder, "gray_depth")
   
    if os.path.exists(temp_folder):
        shutil.rmtree(temp_folder)
    os.makedirs(temp_folder)
    
    # style img in rgb
    rgb_style_folder = os.path.join(temp_folder, "rgb_style")
    
    #if os.path.exists(rgb_style_folder):
    #    shutil.rmtree(rgb_style_folder)
    #os.makedirs(rgb_style_folder)
    
    #shutil.copy(style_image_path, os.path.join(rgb_style_folder, os.path.basename(style_image_path)))
    
    # style depth map in gray scale
    gray_depth_style_folder = os.path.join(temp_folder, "gray_depth_style")
    
    #if os.path.exists(gray_depth_style_folder):
    #    shutil.rmtree(gray_depth_style_folder)
    #os.makedirs(gray_depth_style_folder)
    
    #shutil.copy(style_gray_depth_path, os.path.join(gray_depth_style_folder, os.path.basename(style_gray_depth_path)))
    
    gray_style_folder = os.path.join(temp_folder, "gray_style")
    
    
    try:
        # Copy the entire folder to the new location
        shutil.copytree("temp_images/rgb_style", rgb_style_folder)
    except Exception as e:
        print(f"Error: {e}")
        
    try:
        # Copy the entire folder to the new location
        shutil.copytree("temp_images/gray_depth_style", gray_depth_style_folder)  
    except Exception as e:
        print(f"Error: {e}")
        
    try:
        # Copy the entire folder to the new location
        shutil.copytree("temp_images/gray_style", gray_style_folder)  
    except Exception as e:
        print(f"Error: {e}")         
        
        
        
    
    # Extract RGB and Depth images
    extract_rgb_and_depth(image_folder, rgb_folder, depth_folder)
    
    
    # Convert selected images and style image to grayscale
    convert_to_grayscale(rgb_folder, gray_folder)
    convert_to_grayscale(depth_folder, gray_depth_folder)
    #convert_single_image_to_grayscale(style_image_path, gray_style_folder)
    
    # prepocessing style imgs folder
    #multi_and_rename_style_imgs(gray_style_folder)
    
    # Prepocessing rendered imgs folder
    convert_and_rename_imgs(depth_folder)
    convert_and_rename_imgs(rgb_folder)
    convert_and_rename_imgs(gray_folder)
    convert_and_rename_imgs(gray_depth_folder)
    
    
    # Compute SIFID score
    rgb_score = run_sifid(rgb_style_folder, rgb_folder)
    gray_score = run_sifid(gray_style_folder, gray_folder)
    gray_depth_score = run_sifid(gray_depth_style_folder, depth_folder)
    
    print(print("SIFID Score rgb:", rgb_score))
    print(print("SIFID Score gray:", gray_score))
    print(print("SIFID Score gray depth:", gray_depth_score))
    
    
if __name__ == "__main__":
    temp_folder = "temp_test"
    image_folder = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/demo/dnerf_style_trex_pearl_color/imgs_specific_time/rgbd"
    #style_image_path = "data/style/styleD/wall.jpg"  # Define the path to the style image
    #style_gray_depth_path = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/flame_steak/flame_steak_scream/nv3d_flame_salmon_style_pearl_zoe_first_depth_transfer/style_depth.png"
    
    image_list = None
    main(image_folder, None, None, image_list, temp_folder)
