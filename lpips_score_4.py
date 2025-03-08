import lpips
import torch
import torchvision.transforms as transforms
from PIL import Image
import os

# Initialize LPIPS loss function
loss_fn_alex = lpips.LPIPS(net='alex')  # or 'vgg' for different perceptual loss

# Define image transformations (convert to tensor, normalize to [-1,1])
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),  # Convert to tensor (scales to [0,1])
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize to [-1,1]
])

# Load the style image
style_depth = "temp_images/gray_depth_style/000.jpg"
style_depth = Image.open(style_depth).convert("RGB")
style_depth = transform(style_depth).unsqueeze(0)  # Add batch dimension

style_rgb= "data/style/styleD/pearl.jpg"
style_rgb = Image.open(style_rgb).convert("RGB")
style_rgb = transform(style_rgb).unsqueeze(0)  # Add batch dimension

# Folder containing images
image_folder = "/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/demo/cook_spinach/pearl/nv3d_coffee_martini_demo_pearl_color/imgs_path_all/rgbd"


# Compute LPIPS scores
lpips_rgb_scores = []
lpips_depth_scores = []
for filename in os.listdir(image_folder):
    if filename.endswith((".png", ".jpg", ".jpeg")):
        image_path = os.path.join(image_folder, filename)
        img = Image.open(image_path).convert("RGB")
        # Get image dimensions
        width, height = img.size

        # Extract the right half (Depth map)
        depth_map = img.crop((width // 2, 0, width, height))  # (left, upper, right, lower)
        # Apply transformations
        depth_map = transform(depth_map).unsqueeze(0)  # Add batch dimension
        
        rgb_image = img.crop((0, 0, width // 2, height))  # (left, upper, right, lower)
        rgb_image = transform(rgb_image).unsqueeze(0)  # Process it

        # Compute LPIPS distance for RGB
        score_rgb = loss_fn_alex(style_rgb, rgb_image)
        lpips_rgb_scores.append(score_rgb.item())

        # Compute LPIPS distance for Depth
        score_depth = loss_fn_alex(style_depth, depth_map)
        lpips_depth_scores.append(score_depth.item())

# Compute the average LPIPS scores
avg_lpips_rgb = sum(lpips_rgb_scores) / len(lpips_rgb_scores) if lpips_rgb_scores else 0
avg_lpips_depth = sum(lpips_depth_scores) / len(lpips_depth_scores) if lpips_depth_scores else 0

print(f"Average LPIPS Score (RGB): {avg_lpips_rgb:.4f}")
print(f"Average LPIPS Score (Depth): {avg_lpips_depth:.4f}")
