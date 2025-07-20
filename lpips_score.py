import lpips
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import argparse
import json

def main(args):
    # Initialize LPIPS loss function
    loss_fn = lpips.LPIPS(net='alex')

    # Define transformations
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Load style image
    style_img = Image.open(args.style_image).convert("RGB")
    style_img = transform(style_img).unsqueeze(0)
    
    style_img_gray = Image.open(args.style_image).convert("L")  # Grayscale
    style_img_gray = style_img_gray.convert("RGB")  # Replicate grayscale to 3 channels
    style_img_gray = transform(style_img_gray).unsqueeze(0)  # Now safe to apply transform
    
    # Prepare image folder
    lpips_rgb_scores = []
    lpips_depth_scores = []

    for filename in os.listdir(args.img_folder):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            image_path = os.path.join(args.img_folder, filename)
            img = Image.open(image_path).convert("RGB")
            width, height = img.size

            # Split into RGB and Depth
            depth_map = img.crop((width // 2, 0, width, height))
            rgb_image = img.crop((0, 0, width // 2, height))

            depth_map = transform(depth_map).unsqueeze(0)
            rgb_image = transform(rgb_image).unsqueeze(0)

            score_rgb = loss_fn(style_img, rgb_image)
            score_depth = loss_fn(style_img_gray, depth_map)
            
            lpips_rgb_scores.append(score_rgb.item())
            lpips_depth_scores.append(score_depth.item())

    avg_lpips_rgb = sum(lpips_rgb_scores) / len(lpips_rgb_scores) if lpips_rgb_scores else 0
    avg_lpips_depth = sum(lpips_depth_scores) / len(lpips_depth_scores) if lpips_depth_scores else 0

    result = {
    "style_image": args.style_image,
    "img_folder": args.img_folder,
    "average_lpips_rgb": avg_lpips_rgb,
    "average_lpips_depth": avg_lpips_depth
    }

    os.makedirs(args.output_dir, exist_ok=True)
    img_folder_parent = os.path.basename(os.path.dirname(args.img_folder))  # jumpingjacks_refnpr_pearl
    img_folder_leaf = os.path.basename(os.path.dirname(os.path.dirname(args.img_folder)))  # imgs_path_all
   

    # Construct result filename
    result_filename = f"{img_folder_parent}_{img_folder_leaf}.json"
    result_path = os.path.join(args.output_dir, result_filename)

    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Saved LPIPS score to {result_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute LPIPS score between style image and image folder content")
    parser.add_argument("--img_folder", type=str, required=True, help="Path to folder with composite RGB+depth images")
    parser.add_argument("--style_image", type=str, required=True, help="Path to style image")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save results JSON file")
    args = parser.parse_args()
    main(args)
    
    
