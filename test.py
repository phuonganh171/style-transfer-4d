import imageio
import numpy as np

style_img = imageio.imread('./data/style/styleD/pearl.jpg').astype(np.float32) / 255.0
depth_style_img = imageio.imread('./data/style/styleD/pearl_depth.png').astype(np.float32)
depth_style_img = np.repeat(depth_style_img[:, :, np.newaxis], 3, axis=2)

print(f' depth before normalization: {depth_style_img.shape}')
print(f' depth before normalization: {depth_style_img}')

depth_style_min_val = np.min(depth_style_img)
depth_style_max_val = np.max(depth_style_img)
depth_style_normalized = (depth_style_img - depth_style_min_val)/(depth_style_max_val - depth_style_min_val)

print(f' depth after normalization: {depth_style_normalized.shape}')
print(f' depth after normalization: {depth_style_normalized}')
                    

imageio.imwrite(
        f'imgs/style_image.png',
        np.clip(style_img * 255.0, 0.0, 255.0).astype(np.uint8),
    )
imageio.imwrite(
        f'imgs/style_depth.png',
        np.clip(depth_style_normalized * 255.0, 0.0, 255.0).astype(np.uint8),
    )

print("hola")
print(depth_style_img.astype(np.uint8))