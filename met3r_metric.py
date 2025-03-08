# met3r_calculate.py
import imageio
import numpy as np
import torch
from met3r import MEt3R
from torchvision import transforms
import os
import json
from PIL import Image

IMG_SIZE = 256

import os
from PIL import Image

def extract_depth_images(image_folder, output_folder):
    """Extracts the right (depth) part of each image and saves it to output_folder."""
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in sorted(os.listdir(image_folder)):
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(image_folder, filename)
            img = Image.open(img_path)
            
            # Get image dimensions
            width, height = img.size
            
            # Crop the right half (depth part)
            depth_part = img.crop((width // 2, 0, width, height))
            
            # Save the extracted depth image
            depth_part.save(os.path.join(output_folder, filename))

    print(f"Extracted depth images saved to: {output_folder}")


def calculate_met3r_scores(image_folder, style, output_file):
    # Initialize MEt3R
    metric = MEt3R(
        img_size=IMG_SIZE,
        use_norm=True,
        feat_backbone="dino16",
        featup_weights="mhamilton723/FeatUp",
        dust3r_weights="naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
        use_mast3r_dust3r=True
    ).cuda()

    # Define image preprocessing
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Load images from the folder
    image_paths = sorted([os.path.join(image_folder, f) for f in os.listdir(image_folder)
                         if f.endswith(('.png', '.jpg', '.jpeg'))])

    # Ensure even number of images
    if len(image_paths) % 2 != 0:
        image_paths = image_paths[:-1]

    # Load and preprocess images
    images = [transform(Image.fromarray(imageio.imread(img_path))) for img_path in image_paths]

    # Form pairs
    image_pairs = []
    for i in range(0, len(images), 2):
        pair = torch.stack([images[i], images[i+1]])
        image_pairs.append(pair)

    inputs = torch.stack(image_pairs).cuda()

    # Calculate scores
    scores = []
    frame_indices = []

    for i in range(len(inputs)):
        score, *_ = metric(
            images=inputs[i:i+1],
            return_overlap_mask=False,
            return_score_map=False,
            return_projections=False
        )
        scores.append(score.mean().item())
        frame_indices.append(i * 2)

    # Save results
    results = {
        'scores': scores,
        'frame_indices': frame_indices,
        'average_score': float(np.mean(scores))
    }

    # Save to JSON file
    output_file = os.path.join('/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/met3r', f'{style}_score_{output_file}_new.json')
    with open(output_file, 'w') as f:
        json.dump(results, f)

    print(f"Average MEt3R score: {np.mean(scores):.4f}")
    print(f"Results saved to: {output_file}")

    # Clear GPU memory
    torch.cuda.empty_cache()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    image_folder_arf = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/arf/arf/nv3d_cut_roasted_beef_style_arf_skull/imgs_path_all/rgbd"
    iamge_folder_ref = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/cut_roasted_beef_refnpr_skull/imgs_path_all/rgbd"
    image_folder_sdyrf = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/s-dyrf/neural3D_NDC/cut_roasted_beef/cut_roasted_beef_skull/baseline/imgs_path_all/rgbd"
    image_folder_demo = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/demo/cook_spinach/pearl/nv3d_cut_roasted_beef_demo_skull_color/imgs_path_all/rgbd"
    
    extract_depth_images(image_folder_arf, "met3r/arf_depth")
    extract_depth_images(image_folder_arf, "met3r/ref_depth")
    extract_depth_images(image_folder_arf, "met3r/sdyrf_depth")
    extract_depth_images(image_folder_arf, "met3r/demo_depth")
    
    
    parser.add_argument('--style', type=str, required=True, help='style img')
    args = parser.parse_args()
    
    calculate_met3r_scores("met3r/arf_depth", args.style, 'arf')
    calculate_met3r_scores("met3r/ref_depth", args.style, 'refnpr')
    calculate_met3r_scores("met3r/sdyrf_depth", args.style, 'sdyrf')
    calculate_met3r_scores("met3r/demo_depth", args.style, 'demo')
    