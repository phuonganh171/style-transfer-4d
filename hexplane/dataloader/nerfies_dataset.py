import json
import os
import glob
import gc
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .ray_utils import get_ray_directions_blender, get_rays


def normalize(v):
    """Normalize a vector."""
    return v / np.linalg.norm(v)


def average_poses(poses):
    """
    Calculate the average pose, which is then used to center all poses
    using @center_poses. Its computation is as follows:
    1. Compute the center: the average of pose centers.
    2. Compute the z axis: the normalized average z axis.
    3. Compute axis y': the average y axis.
    4. Compute x' = y' cross product z, then normalize it as the x axis.
    5. Compute the y axis: z cross product x.

    Note that at step 3, we cannot directly use y' as y axis since it's
    not necessarily orthogonal to z axis. We need to pass from x to y.
    Inputs:
        poses: (N_images, 3, 4)
    Outputs:
        pose_avg: (3, 4) the average pose
    """
    # 1. Compute the center
    center = poses[..., 3].mean(0)  # (3)

    # 2. Compute the z axis
    z = normalize(poses[..., 2].mean(0))  # (3)

    # 3. Compute axis y' (no need to normalize as it's not the final output)
    y_ = poses[..., 1].mean(0)  # (3)

    # 4. Compute the x axis
    x = normalize(np.cross(z, y_))  # (3)

    # 5. Compute the y axis (as z and x are normalized, y is already of norm 1)
    y = np.cross(x, z)  # (3)

    pose_avg = np.stack([x, y, z, center], 1)  # (3, 4)

    return pose_avg


def center_poses(poses, blender2opencv):
    """
    Center the poses so that we can use NDC.
    See https://github.com/bmild/nerf/issues/34
    Inputs:
        poses: (N_images, 3, 4)
    Outputs:
        poses_centered: (N_images, 3, 4) the centered poses
        pose_avg: (3, 4) the average pose
    """
    poses = poses @ blender2opencv
    pose_avg = average_poses(poses)  # (3, 4)
    pose_avg_homo = np.eye(4)
    pose_avg_homo[:3] = pose_avg  # convert to homogeneous coordinate for faster computation
    pose_avg_homo = pose_avg_homo
    # by simply adding 0, 0, 0, 1 as the last row
    last_row = np.tile(np.array([0, 0, 0, 1]), (len(poses), 1, 1))  # (N_images, 1, 4)
    poses_homo = np.concatenate([poses, last_row], 1)  # (N_images, 4, 4) homogeneous coordinate

    poses_centered = np.linalg.inv(pose_avg_homo) @ poses_homo  # (N_images, 4, 4)
    poses_centered = poses_centered[:, :3]  # (N_images, 3, 4)

    return poses_centered, pose_avg_homo


def load_scene_info(data_dir: str) -> Tuple[np.ndarray, float, float, float]:
    """Loads the scene scale from scene.json.

    Args:
        data_dir: the path to the dataset.

    Returns:
        scene_center: the center of the scene (unscaled coordinates).
        scene_scale: the scale of the scene.
        near: the near plane of the scene (scaled coordinates).
        far: the far plane of the scene (scaled coordinates).

    Raises:
        ValueError if scene.json does not exist.
    """
    scene_json_path = os.path.join(data_dir, 'scene.json')
    if not os.path.exists(scene_json_path):
        raise ValueError(f"scene.json not found at {scene_json_path}")
    
    with open(scene_json_path, 'r') as f:
        scene_json = json.load(f)

    scene_center = np.array(scene_json['center'])
    scene_scale = scene_json['scale']
    near = scene_json['near']
    far = scene_json['far']

    return scene_center, scene_scale, near, far


def _load_image(path: str) -> np.ndarray:
    """Load an image from path."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not load image: {path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR -> RGB
    image = image.astype(np.float32) / 255.0
    return image


def _load_dataset_ids(data_dir: str) -> Tuple[List[str], List[str]]:
    """Loads dataset IDs from dataset.json."""
    dataset_json_path = os.path.join(data_dir, 'dataset.json')
    if not os.path.exists(dataset_json_path):
        raise ValueError(f"dataset.json not found at {dataset_json_path}")
    
    with open(dataset_json_path, 'r') as f:
        dataset_json = json.load(f)
        train_ids = dataset_json['train_ids']
        val_ids = dataset_json['val_ids']

    train_ids = [str(i) for i in train_ids]
    val_ids = [str(i) for i in val_ids]

    return train_ids, val_ids


def load_camera(camera_path: str, scale_factor: float = 1.0, 
                scene_center: np.ndarray = None, scene_scale: float = None) -> Dict[str, Any]:
    """Loads camera from JSON file.

    Args:
        camera_path: path to camera JSON file.
        scale_factor: factor to scale the camera image by.
        scene_center: the center of the scene where the camera will be centered to.
        scene_scale: the scale of the scene by which the camera will also be scaled by.

    Returns:
        A dictionary containing camera parameters.
    """
    if not os.path.exists(camera_path):
        raise FileNotFoundError(f"Camera file not found: {camera_path}")
    
    with open(camera_path, 'r') as f:
        camera_data = json.load(f)
    
    # Extract camera parameters - handle different formats
    focal_length = camera_data['focal_length']
    if isinstance(focal_length, (int, float)):
        # Single focal length value
        focal_length = [focal_length, focal_length]
    elif isinstance(focal_length, list) and len(focal_length) == 1:
        # Single value in list
        focal_length = [focal_length[0], focal_length[0]]
    
    camera = {
        'orientation': np.array(camera_data['orientation']),
        'position': np.array(camera_data['position']),
        'focal_length': focal_length,
        'principal_point': np.array(camera_data['principal_point']),
        'radial_distortion': np.array(camera_data.get('radial_distortion', [0.0, 0.0, 0.0])),
        'tangential_distortion': np.array(camera_data.get('tangential_distortion', [0.0, 0.0])),
        'skew': camera_data.get('skew', 0.0),
        'image_size': camera_data['image_size']
    }
    
    if scale_factor != 1.0:
        camera['focal_length'] = [f * scale_factor for f in camera['focal_length']]
        camera['principal_point'] = camera['principal_point'] * scale_factor
        camera['image_size'] = [int(s * scale_factor) for s in camera['image_size']]
    
    # Transform coordinates to match HexPlane's expected coordinate system
    if scene_center is not None:
        camera['position'] = camera['position'] - scene_center
    if scene_scale is not None:
        camera['position'] = camera['position'] * scene_scale
    
    # Note: Nerfies coordinate system seems compatible with HexPlane
    # No coordinate transformation needed for now - keeping original coordinates
    # If issues arise, we can add transformations later
    
    return camera


def camera_to_rays(camera: Dict[str, Any], image_shape: Tuple[int, int] = None) -> Dict[str, np.ndarray]:
    """Converts a camera into rays.

    Args:
        camera: the camera dictionary.
        image_shape: force the shape of the image. Default None.

    Returns:
        A dictionary of rays. Contains:
            `origins`: the origin of each ray.
            `directions`: unit vectors representing the direction of each ray.
            `pixels`: the pixel centers of each ray.
    """
    if image_shape is None:
        image_shape = camera['image_size']
    
    H, W = image_shape
    
    # Create pixel grid
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    pixels = np.stack([i, j], axis=-1).astype(np.float32)
    
    # Convert to normalized coordinates
    fx, fy = camera['focal_length']
    cx, cy = camera['principal_point']
    
    # Apply principal point offset
    pixels_centered = pixels - np.array([cx, cy])
    
    # Apply focal length
    pixels_normalized = pixels_centered / np.array([fx, fy])
    
    # Add homogeneous coordinate
    pixels_homogeneous = np.concatenate([pixels_normalized, np.ones((H, W, 1))], axis=-1)
    
    # Convert to world coordinates
    orientation = camera['orientation']  # 3x3 rotation matrix
    position = camera['position']  # 3D position
    
    # Transform pixels to world directions
    directions = pixels_homogeneous @ orientation.T  # (H, W, 3)
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    
    # Ensure directions are properly normalized and in the right coordinate system
    # This helps with the coordinate system transformation
    directions = directions.astype(np.float32)
    
    # Create origins (camera position repeated for all pixels)
    origins = np.tile(position, (H, W, 1)).astype(np.float32)
    
    return {
        'origins': origins,
        'directions': directions.astype(np.float32),
        'pixels': pixels.astype(np.float32),
    }


class NerfiesDataset(Dataset):
    def __init__(
        self,
        datadir,
        split="train",
        downsample=1.0,
        is_stack=False,
        cal_fine_bbox=False,
        N_vis=-1,
        time_scale=1.0,
        scene_bbox_min=[-1.0, -1.0, -1.0],
        scene_bbox_max=[1.0, 1.0, 1.0],
        N_random_pose=1000,
        image_scale=1,
    ):
        self.root_dir = datadir
        self.split = split
        self.downsample = downsample
        self.is_stack = is_stack
        self.N_vis = N_vis
        self.time_scale = time_scale
        self.scene_bbox = torch.tensor([scene_bbox_min, scene_bbox_max])
        self.image_scale = image_scale
        
        # Load scene information
        self.scene_center, self.scene_scale, self.near, self.far = load_scene_info(datadir)
        
        # Scale near/far planes to a more reasonable range for HexPlane
        # Nerfies datasets often have very small depth ranges
        depth_range = self.far - self.near
        if depth_range < 2.0:  # If depth range is too small
            # Scale to a more reasonable range
            self.near = 0.1
            self.far = 2.0
            print(f"Warning: Small depth range detected ({depth_range:.3f}). Scaling to [{self.near}, {self.far}]")
        
        self.near_far = [self.near, self.far]
        
        # Load dataset IDs
        self.train_ids, self.val_ids = _load_dataset_ids(datadir)
        
        # Set up paths - check for available image scales
        self.rgb_dir = self._find_rgb_directory(datadir, image_scale)
        self.camera_dir = os.path.join(datadir, 'camera')
        
        # Load metadata if available
        metadata_path = os.path.join(datadir, 'metadata.json')
        self.metadata_dict = None
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata_dict = json.load(f)
        
        # Get the appropriate IDs for this split
        if split == "train":
            self.item_ids = self.train_ids
        else:
            self.item_ids = self.val_ids
        
        # Set up transforms
        self.transform = T.ToTensor()
        
        # Set dataset properties
        self.white_bg = False
        self.ndc_ray = False
        self.depth_data = False
        
        # Calculate image dimensions BEFORE loading meta
        if len(self.item_ids) > 0:
            # Get image dimensions from first image
            first_img_path = os.path.join(self.rgb_dir, f'{self.item_ids[0]}.png')
            if os.path.exists(first_img_path):
                img = _load_image(first_img_path)
                H, W = img.shape[:2]
                self.img_wh = (W, H)
            else:
                # Fallback to default dimensions
                self.img_wh = (800, 600)
        else:
            self.img_wh = (800, 600)
        
        # Load the data
        self.load_meta()
        
        # Initialize random poses for training
        if split == "train":
            self.init_random_pose()
    
    def _find_rgb_directory(self, datadir: str, image_scale: int) -> str:
        """Find the RGB directory with the specified scale or the closest available scale."""
        rgb_base_dir = os.path.join(datadir, 'rgb')
        
        # Check if the requested scale exists
        requested_dir = os.path.join(rgb_base_dir, f'{image_scale}x')
        if os.path.exists(requested_dir):
            return requested_dir
        
        # Find available scales
        available_scales = []
        if os.path.exists(rgb_base_dir):
            for item in os.listdir(rgb_base_dir):
                if item.endswith('x') and os.path.isdir(os.path.join(rgb_base_dir, item)):
                    try:
                        scale = int(item[:-1])  # Remove 'x' and convert to int
                        available_scales.append(scale)
                    except ValueError:
                        continue
        
        if not available_scales:
            raise ValueError(f"No RGB directories found in {rgb_base_dir}")
        
        # Find the closest scale
        available_scales.sort()
        closest_scale = min(available_scales, key=lambda x: abs(x - image_scale))
        
        print(f"Requested scale {image_scale}x not found. Using {closest_scale}x instead.")
        print(f"Available scales: {sorted(available_scales)}")
        
        return os.path.join(rgb_base_dir, f'{closest_scale}x')
    
    def load_meta(self):
        """Load all metadata, images, and rays."""
        print(f"Loading {self.split} data from {self.root_dir}")
        
        all_rays = []
        all_rgbs = []
        all_times = []
        all_poses = []
        
        for i, item_id in enumerate(self.item_ids):
            # Load image - handle different naming formats
            img_path = os.path.join(self.rgb_dir, f'{item_id}.png')
            if not os.path.exists(img_path):
                # Try alternative naming formats
                alt_paths = [
                    os.path.join(self.rgb_dir, f'{item_id:06d}.png'),  # 000001.png format
                    os.path.join(self.rgb_dir, f'{item_id}.jpg'),      # .jpg extension
                    os.path.join(self.rgb_dir, f'{item_id:06d}.jpg'),  # 000001.jpg format
                ]
                
                img_path = None
                for alt_path in alt_paths:
                    if os.path.exists(alt_path):
                        img_path = alt_path
                        break
                
                if img_path is None:
                    print(f"Warning: Image not found for {item_id}. Tried: {img_path} and alternatives")
                    continue
            
            img = _load_image(img_path)
            H, W = img.shape[:2]
            
            # Load camera - handle different naming formats
            camera_path = os.path.join(self.camera_dir, f'{item_id}.json')
            if not os.path.exists(camera_path):
                # Try alternative naming formats
                alt_camera_paths = [
                    os.path.join(self.camera_dir, f'{item_id:06d}.json'),  # 000001.json format
                ]
                
                camera_path = None
                for alt_path in alt_camera_paths:
                    if os.path.exists(alt_path):
                        camera_path = alt_path
                        break
                
                if camera_path is None:
                    print(f"Warning: Camera not found for {item_id}. Tried: {camera_path} and alternatives")
                    continue
            
            camera = load_camera(
                camera_path,
                scale_factor=1.0 / self.downsample,
                scene_center=self.scene_center,
                scene_scale=self.scene_scale
            )
            
            # Convert camera to rays
            rays_data = camera_to_rays(camera, (H, W))
            
            # Create pose matrix from camera
            orientation = camera['orientation']
            position = camera['position']
            pose = np.eye(4)
            pose[:3, :3] = orientation
            pose[:3, 3] = position
            all_poses.append(pose)
            
            # Get time from metadata or use frame index
            if self.metadata_dict and item_id in self.metadata_dict:
                time = self.metadata_dict[item_id].get('time', i / max(1, len(self.item_ids) - 1))
            else:
                time = i / max(1, len(self.item_ids) - 1)
            
            # Convert to rays format expected by HexPlane
            rays_o = rays_data['origins'].reshape(-1, 3)
            rays_d = rays_data['directions'].reshape(-1, 3)
            rays = np.concatenate([rays_o, rays_d], axis=1)  # (H*W, 6)
            
            num_rays = rays.shape[0]
            
            all_rays.append(torch.FloatTensor(rays))
            all_rgbs.append(torch.FloatTensor(img.reshape(-1, 3)))
            # Expand time to match each ray (same as dnerf line 219)
            cur_time = torch.tensor(time).expand(num_rays, 1)
            all_times.append(cur_time)
            
            if i % 10 == 0:
                print(f"Loaded {i+1}/{len(self.item_ids)} items")
        
        if len(all_rays) == 0:
            raise ValueError(f"No valid data found in {self.root_dir}")
        
        # Stack all data (same structure as dnerf dataset)
        if not self.is_stack:
            # Concatenate all rays, rgbs, and times
            self.all_rays = torch.cat(all_rays, 0)  # (len(frames)*h*w, 6)
            self.all_rgbs = torch.cat(all_rgbs, 0)  # (len(frames)*h*w, 3)
            self.all_times = torch.cat(all_times, 0)  # (len(frames)*h*w, 1)
        else:
            # Stack all images
            self.all_rays = torch.stack(all_rays, 0)  # (len(frames), h*w, 6)
            self.all_rgbs = torch.stack(all_rgbs, 0).reshape(-1, *self.img_wh[::-1], 3)  # (len(frames), h, w, 3)
            self.all_times = torch.stack(all_times, 0)  # (len(frames), h*w, 1)
        
        # Store poses for potential use
        self.poses = torch.FloatTensor(np.stack(all_poses, 0))  # (N_images, 4, 4)
        
        # Apply time scaling
        self.all_times = self.time_scale * (self.all_times * 2.0 - 1.0)
        
        print(f"Loaded {len(all_rays)} images with {self.all_rays.shape} rays")
        print(f"Scene center: {self.scene_center}")
        print(f"Scene scale: {self.scene_scale}")
        print(f"Near/Far: [{self.near}, {self.far}]")
        print(f"Depth range: {self.far - self.near}")
        
        # Print some sample ray statistics for debugging
        sample_rays = self.all_rays[:1000]  # First 1000 rays
        origins = sample_rays[:, :3]
        directions = sample_rays[:, 3:6]
        print(f"Sample ray origins range: [{origins.min():.3f}, {origins.max():.3f}]")
        print(f"Sample ray directions range: [{directions.min():.3f}, {directions.max():.3f}]")
    
    def init_random_pose(self):
        """Initialize random poses for training."""
        self.N_random_pose = 1000  # Default value
        # This can be extended to generate random poses if needed
        pass
    
    def define_transforms(self):
        """Define image transforms."""
        self.transform = T.ToTensor()
    
    def define_proj_mat(self):
        """Define projection matrices."""
        # This would be used for NDC conversion if needed
        pass
    
    def world2ndc(self, points, lindisp=None):
        """Convert world coordinates to NDC."""
        device = points.device
        center = torch.mean(self.scene_bbox, axis=0).float().view(1, 1, 3)
        radius = (self.scene_bbox[1] - center).float().view(1, 1, 3)
        return (points - center.to(device)) / radius.to(device)
    
    def __len__(self):
        return len(self.all_rgbs)
    
    def __getitem__(self, idx):
        if self.split == "train":
            sample = {
                "rays": self.all_rays[idx],
                "rgbs": self.all_rgbs[idx],
                "time": self.all_times[idx],
            }
        else:
            img = self.all_rgbs[idx]
            rays = self.all_rays[idx]
            time = self.all_times[idx]
            sample = {"rays": rays, "rgbs": img, "time": time}
        return sample
    
    def get_val_pose(self):
        """Get validation poses for rendering."""
        # Generate circular poses around the scene
        angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        radius = 3.0  # Adjust based on scene scale
        
        render_poses = []
        for angle in angles:
            # Create pose matrix
            pose = np.eye(4)
            pose[:3, 3] = [radius * np.cos(angle), 0, radius * np.sin(angle)]
            # Look at center
            center = np.array([0, 0, 0])
            forward = center - pose[:3, 3]
            forward = forward / np.linalg.norm(forward)
            right = np.cross(forward, np.array([0, 1, 0]))
            right = right / np.linalg.norm(right)
            up = np.cross(right, forward)
            pose[:3, :3] = np.column_stack([right, up, forward])
            render_poses.append(pose)
        
        render_poses = torch.FloatTensor(np.stack(render_poses, 0))
        render_times = torch.linspace(0.0, 1.0, render_poses.shape[0]) * 2.0 - 1.0
        return render_poses, self.time_scale * render_times
    
    def get_val_rays(self):
        """Get validation rays for rendering."""
        val_poses, val_times = self.get_val_pose()
        rays_all = []
        
        for i in range(val_poses.shape[0]):
            c2w = torch.FloatTensor(val_poses[i])
            # Create directions for the pose
            H, W = self.img_wh[1], self.img_wh[0]  # Note: img_wh is (W, H)
            directions = get_ray_directions_blender(H, W, [self.img_wh[0] * 0.5, self.img_wh[1] * 0.5])
            rays_o, rays_d = get_rays(directions, c2w)
            rays = torch.cat([rays_o, rays_d], 1)
            rays_all.append(rays)
        
        return rays_all, val_times