import copy
import glob
import os
import math
import sys
import gc
import glob
from PIL import Image

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from icecream import ic
import random
import cv2

from hexplane.render.render import OctreeRender_trilinear_fast as renderer
from hexplane.render.render import evaluation
from hexplane.render.util.Reg import TVLoss, compute_dist_loss
from hexplane.render.util.Sampling import GM_Resi, cal_n_samples
from hexplane.render.util.util import N_to_reso
from hexplane.render.util.nn_loss import NNLoss, match_colors_for_image_set



class SimpleSampler:
    """
    A sampler that samples a batch of ids randomly.
    """

    def __init__(self, total, batch):
        self.total = total
        self.batch = batch
        self.curr = total
        self.ids = None

    def nextids(self):
        self.curr += self.batch
        if self.curr + self.batch > self.total:
            self.ids = torch.LongTensor(np.random.permutation(self.total))
            self.curr = 0
        return self.ids[self.curr : self.curr + self.batch]


class StyleTrainer:
    def __init__(
        self,
        model,
        cfg,
        reso_cur,
        train_dataset,
        test_dataset,
        summary_writer,
        logfolder,
        device,
        style_img,
        style_img_path
        
    ):
        self.model = model
        self.cfg = cfg
        self.reso_cur = reso_cur
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.summary_writer = summary_writer
        self.logfolder = logfolder
        self.device = device
        #self.style_imgs_o = style_imgs_o
        #self.tmpl_ids = tmpl_ids
        self.style_img = style_img
        self.style_img_path = style_img_path
        
        # Zoe Model
        torch.hub.help("intel-isl/MiDaS", "DPT_BEiT_L_384", force_reload=True)
        repo = "isl-org/ZoeDepth"
        # Zoe_N
        model_zoe_n = torch.hub.load(repo, "ZoeD_N", pretrained=True)
        self.zoe = model_zoe_n.to(device)
        

    def get_lr_decay_factor(self, step):
        """
        Calculate the learning rate decay factor = current_lr / initial_lr.
        """
        if self.cfg.optim.lr_decay_step == -1:
            self.cfg.optim.lr_decay_step = self.cfg.optim.n_iters

        if self.cfg.optim.lr_decay_type == "exp":  # exponential decay
            lr_factor = self.cfg.optim.lr_decay_target_ratio ** (
                step / self.cfg.optim.lr_decay_step
            )
        elif self.cfg.optim.lr_decay_type == "linear":  # linear decay
            lr_factor = self.cfg.optim.lr_decay_target_ratio + (
                1 - self.cfg.optim.lr_decay_target_ratio
            ) * (1 - step / self.cfg.optim.lr_decay_step)
        elif self.cfg.optim.lr_decay_type == "cosine":  # consine decay
            lr_factor = self.cfg.optim.lr_decay_target_ratio + (
                1 - self.cfg.optim.lr_decay_target_ratio
            ) * 0.5 * (1 + math.cos(math.pi * step / self.cfg.optim.lr_decay_step))

        return lr_factor

    def get_voxel_upsample_list(self):
        """
        Precompute  spatial and temporal grid upsampling sizes.
        """
        upsample_list = self.cfg.model.upsample_list
        if (
            self.cfg.model.upsampling_type == "unaligned"
        ):  # logaritmic upsampling. See explation of "unaligned" in model/__init__.py.
            N_voxel_list = (
                torch.round(
                    torch.exp(
                        torch.linspace(
                            np.log(self.cfg.model.N_voxel_init),
                            np.log(self.cfg.model.N_voxel_final),
                            len(upsample_list) + 1,
                        )
                    )
                ).long()
            ).tolist()[1:]
        elif (
            self.cfg.model.upsampling_type == "aligned"
        ):  # aligned upsampling doesn't need precompute N_voxel_list.
            N_voxel_list = None
        # logaritmic upsampling for time grid.
        Time_grid_list = (
            torch.round(
                torch.exp(
                    torch.linspace(
                        np.log(self.cfg.model.time_grid_init),
                        np.log(self.cfg.model.time_grid_final),
                        len(upsample_list) + 1,
                    )
                )
            ).long()
        ).tolist()[1:]
        self.N_voxel_list = N_voxel_list
        self.Time_grid_list = Time_grid_list

    def sample_data(self, train_dataset, iteration):
        """
        Sample a batch of data from the dataset.
        """
        train_depth = None
        # sample rays: shuffle all the rays of training dataset and sampled a batch of rays from them.
        if self.cfg.data.datasampler_type == "rays":
            ray_idx = self.sampler.nextids()
            data = train_dataset[ray_idx]
            rays_train, rgb_train, frame_time = (
                data["rays"],
                data["rgbs"].to(self.device),
                data["time"],
            )
            if self.depth_data:
                train_depth = data["depths"].to(self.device)
        # sample images: randomly pick one image from the training dataset and sample a batch of rays from all the rays of the image.
        elif self.cfg.data.datasampler_type == "images":
            img_i = self.sampler.nextids()
            data = train_dataset[img_i]
            rays_train, rgb_train, frame_time = (
                data["rays"],
                data["rgbs"].to(self.device).view(-1, 3),
                data["time"],
            )
            select_inds = torch.randperm(rays_train.shape[0])[
                : self.cfg.optim.batch_size
            ]
            rays_train = rays_train[select_inds]
            rgb_train = rgb_train[select_inds]
            frame_time = frame_time[select_inds]
            if self.depth_data:
                train_depth = data["depths"].to(self.device).view(-1, 1)[select_inds]
        # hierarchical sampling from dyNeRF: hierachical sampling involves three stages of samplings.
        elif self.cfg.data.datasampler_type == "hierach":
            # Stage 1: randomly sample a single image from an arbitrary camera.
            # And sample a batch of rays from all the rays of the image based on the difference of global median and local values.
            # Stage 1 only samples key-frames, which is the frame every self.cfg.data.key_f_num frames.
            if iteration <= self.cfg.data.stage_1_iteration:
                cam_i = np.random.choice(train_dataset.all_rgbs.shape[0])
                index_i = np.random.choice(
                    train_dataset.all_rgbs.shape[1] // self.cfg.data.key_f_num
                )
                rgb_train = (
                    train_dataset.all_rgbs[cam_i, index_i * self.cfg.data.key_f_num]
                    .view(-1, 3)
                    .to(self.device)
                )
                rays_train = train_dataset.all_rays[cam_i].view(-1, 6)
                frame_time = train_dataset.all_times[
                    cam_i, index_i * self.cfg.data.key_f_num
                ]
                # Calcualte the probability of sampling each ray based on the difference of global median and local values.
                probability = GM_Resi(
                    rgb_train, self.global_mean[cam_i], self.cfg.data.stage_1_gamma
                )
                select_inds = torch.multinomial(
                    probability, self.cfg.optim.batch_size
                ).to(rays_train.device)
                rays_train = rays_train[select_inds]
                rgb_train = rgb_train[select_inds]
                frame_time = torch.ones_like(rays_train[:, 0:1]) * frame_time
            elif (
                iteration
                <= self.cfg.data.stage_2_iteration + self.cfg.data.stage_1_iteration
            ):
                # Stage 2: basically the same as stage 1, but samples all the frames instead of only key-frames.
                cam_i = np.random.choice(train_dataset.all_rgbs.shape[0])
                index_i = np.random.choice(train_dataset.all_rgbs.shape[1])
                rgb_train = (
                    train_dataset.all_rgbs[cam_i, index_i].view(-1, 3).to(self.device)
                )
                rays_train = train_dataset.all_rays[cam_i].view(-1, 6)
                frame_time = train_dataset.all_times[cam_i, index_i]
                probability = GM_Resi(
                    rgb_train, self.global_mean[cam_i], self.cfg.data.stage_2_gamma
                )
                select_inds = torch.multinomial(
                    probability, self.cfg.optim.batch_size
                ).to(rays_train.device)
                rays_train = rays_train[select_inds]
                rgb_train = rgb_train[select_inds]
                frame_time = torch.ones_like(rays_train[:, 0:1]) * frame_time
            else:
                # Stage 3: randomly sample one frame and sample a batch of rays from the sampled frame.
                # TO sample a batch of rays from this frame, we calcualate the value changes of rays compared to nearby timesteps, and sample based on the value changes.
                cam_i = np.random.choice(train_dataset.all_rgbs.shape[0])
                N_time = train_dataset.all_rgbs.shape[1]
                # Sample two adjacent time steps within a range of 25 frames.
                index_i = np.random.choice(N_time)
                index_2 = np.random.choice(
                    min(N_time, index_i + 25) - max(index_i - 25, 0)
                ) + max(index_i - 25, 0)
                rgb_train = (
                    train_dataset.all_rgbs[cam_i, index_i].view(-1, 3).to(self.device)
                )
                rgb_ref = (
                    train_dataset.all_rgbs[cam_i, index_2].view(-1, 3).to(self.device)
                )
                rays_train = train_dataset.all_rays[cam_i].view(-1, 6)
                frame_time = train_dataset.all_times[cam_i, index_i]
                # Calcualte the temporal difference between the two frames as sampling probability.
                probability = torch.clamp(
                    1 / 3 * torch.norm(rgb_train - rgb_ref, p=1, dim=-1),
                    min=self.cfg.data.stage_3_alpha,
                )
                select_inds = torch.multinomial(
                    probability, self.cfg.optim.batch_size
                ).to(rays_train.device)
                rays_train = rays_train[select_inds]
                rgb_train = rgb_train[select_inds]
                frame_time = torch.ones_like(rays_train[:, 0:1]) * frame_time
        return rays_train, rgb_train, frame_time, train_depth

    def init_sampler(self, train_dataset):
        """
        Initialize the sampler for the training dataset.
        """
        if self.cfg.data.datasampler_type == "rays":
            self.sampler = SimpleSampler(len(train_dataset), self.cfg.optim.batch_size)
        elif self.cfg.data.datasampler_type == "images":
            self.sampler = SimpleSampler(len(train_dataset), 1)
        elif self.cfg.data.datasampler_type == "hierach":
            self.global_mean = train_dataset.global_mean_rgb.to(self.device)

    def train(self, global_steps, optim_type):
        torch.cuda.empty_cache()

        # load the training and testing dataset and other settings.
        train_dataset = self.train_dataset
        test_dataset = self.test_dataset
        W, H = self.train_dataset.img_wh
        model = self.model
        # base model before trainning
        model_base = copy.deepcopy(self.model)
        self.depth_data = test_dataset.depth_data
        summary_writer = self.summary_writer
        reso_cur = self.reso_cur

        ndc_ray = train_dataset.ndc_ray  # if the rays are in NDC
        white_bg = test_dataset.white_bg  # if the background is white
        #print(white_bg)

        # Calculate the number of samples for each ray based on the current resolution.
        nSamples = min(
            self.cfg.model.nSamples,
            cal_n_samples(reso_cur, self.cfg.model.step_ratio),
        )

        # Filter the rays based on the bbox
        if (self.cfg.data.datasampler_type == "rays") and (ndc_ray is False):
            allrays, allrgbs, alltimes = (
                train_dataset.all_rays,
                train_dataset.all_rgbs,
                train_dataset.all_times,
            )
            if self.depth_data:
                alldepths = train_dataset.all_depths
            else:
                alldepths = None

            allrays, allrgbs, alltimes, alldepths = model.filtering_rays(
                allrays, allrgbs, alltimes, alldepths, bbox_only=True
            )
            train_dataset.all_rays = allrays
            train_dataset.all_rgbs = allrgbs
            train_dataset.all_times = alltimes
            train_dataset.all_depths = alldepths

        # initialize the data sampler
        self.init_sampler(train_dataset)
        # precompute the voxel upsample list
        self.get_voxel_upsample_list()
        
        trainingSampler = SimpleSampler(train_dataset.all_rays.shape[0], self.cfg.optim.batch_size)

        # Initialiaze TV loss on planse
        tvreg_s = TVLoss()  # TV loss on the spatial planes
        tvreg_s_t = TVLoss(
            1.0, self.cfg.model.TV_t_s_ratio
        )  # TV loss on the spatial-temporal planes

        # initialize the NNFM loss function
        nnfm_loss_fn = NNLoss(device=self.device)
        
        
        if optim_type == 'rgb':
            pbar = tqdm(
                range(global_steps, self.cfg.optim.n_iters),
                miniters=self.cfg.systems.progress_refresh_rate,
                file=sys.stdout,
            )
        elif optim_type == 'style':
            pbar = tqdm(
                range(global_steps, self.cfg.optim.n_iters_style),
                miniters=self.cfg.systems.progress_refresh_rate,
                file=sys.stdout,
            )

        else:
            raise NotImplementedError

        PSNRs, PSNRs_test = [], [0]
        torch.cuda.empty_cache()

        # Initialize the optimizer
        grad_vars = model.get_optparam_groups(self.cfg.optim)
        optimizer = torch.optim.Adam(
            grad_vars, betas=(self.cfg.optim.beta1, self.cfg.optim.beta2)
        )
        
        W, H = train_dataset.img_wh
        # Random noise for depth map
        depth_noise = torch.randn(H, W).to(self.device)
        depth_noise_np = depth_noise.detach().cpu().numpy()
        np.save(f"{self.logfolder}/depth_noise_raw.npy", depth_noise_np)
                        
        for iteration in pbar:
            if optim_type == 'rgb':
                # Sample dat
                rays_train, rgb_train, frame_time, depth = self.sample_data(
                    train_dataset, iteration
                )
                # Render the rgb values of rays
                rgb_map, alphas_map, depth_map, weights, uncertainty = renderer(
                    rays_train,
                    frame_time,
                    model,
                    chunk=self.cfg.optim.batch_size,
                    N_samples=nSamples,
                    white_bg=white_bg,
                    ndc_ray=ndc_ray,
                    device=self.device,
                    is_train=True,
                )

                # Calculate the loss
                loss = torch.mean((rgb_map - rgb_train) ** 2)
                total_loss = loss
                
                
            elif optim_type == 'style':
                if self.cfg.style.dataset_type == "neural3D_NDC":
                    if iteration <= self.cfg.optim.n_iters + 1000:
                        cur_time_idx_list = list(range(0, len(train_dataset), 300))
                    elif iteration <= self.cfg.optim.n_iters + 2000:
                        cur_time_idx_list = list(range(0, len(train_dataset), self.cfg.data.key_f_num))
                    else:
                        cur_time_idx_list = list(range(0, len(train_dataset)))
                elif self.cfg.style.dataset_type == "dnerf":
                    cur_time_idx_list = list(range(0, len(train_dataset)))
                elif self.cfg.style.dataset_type == "nerfies":
                    # For Nerfies dataset, use all available frames
                    # Can be optimized with key frame selection if needed
                    cur_time_idx_list = list(range(0, len(train_dataset)))

                # DEBUG: Check if time line planes are frozen (only print once)
                if iteration == global_steps:
                    print(f"\n=== CHECKING TIME LINE PLANES STATUS ===")
                    for i in range(3):
                        density_time_plane = model.density_line_time[i]
                        app_time_plane = model.app_line_time[i]
                        print(f"Plane {i}: density_time requires_grad={density_time_plane.requires_grad}, app_time requires_grad={app_time_plane.requires_grad}")
                    print("=" * 50)

                num_views = len(cur_time_idx_list)
                img_id = cur_time_idx_list[np.random.randint(low=0, high=num_views)]
                data = train_dataset[img_id]
                samples, gt_rgb, sample_times = data["rays"], data["rgbs"], data["time"]
                rays_train = samples.view(-1, samples.shape[-1])
                rgb_gt = gt_rgb.view(-1, gt_rgb.shape[-1])
                times_train = sample_times.view(-1, sample_times.shape[-1])
                
                
                """ rays_train, rgb_train, frame_time, depth = self.sample_data(
                    train_dataset, iteration
                ) """
                
                total_loss = 0
                loss = 0

                """ tmpl_id = np.random.choice(self.tmpl_ids)
                tmpl_id = 0
                if self.cfg.style.dataset_type == "neural3D_NDC":
                    data = test_dataset[tmpl_id]
                    samples, gt_rgb, sample_times = data["rays"], data["rgbs"], data["time"]

                    rays = samples.view(-1, samples.shape[-1])
                    times = sample_times.view(-1, sample_times.shape[-1])

                    tmpl_gt_sample = self.style_imgs_o[tmpl_id].view(-1, 3).contiguous()
                    idx = np.random.randint(len(tmpl_gt_sample), size=self.cfg.optim.batch_size)
                    tmpl_gt_sample = tmpl_gt_sample[idx]
                    rays_tmpl = rays[idx]
                    times_tmpl = times[idx]
                elif self.cfg.style.dataset_type == "dnerf":
                    sample_times = torch.FloatTensor([(tmpl_id) / 119. * 2.0 - 1.0]) * test_dataset.time_scale
                    data = test_dataset[self.cfg.style.tmpl_idx_test[0]]
                    samples = data["rays"]
                    rays = samples.view(-1, samples.shape[-1])
                    times = sample_times.expand(samples.shape[0], 1)

                    tmpl_gt_sample = self.style_imgs_o[tmpl_id].view(-1, 3).contiguous()
                    idx = np.random.randint(len(tmpl_gt_sample), size=self.cfg.optim.batch_size)
                    tmpl_gt_sample = tmpl_gt_sample[idx]
                    rays_tmpl = rays[idx]
                    times_tmpl = times[idx]

                # Render the rgb values of rays
                rgb_map, _, _, _, _ = renderer(
                    rays_tmpl,
                    times_tmpl,
                    model,
                    chunk=self.cfg.optim.batch_size,
                    N_samples=nSamples,
                    white_bg=white_bg,
                    ndc_ray=ndc_ray,
                    device=self.device,
                    is_train=True,
                )

                # Calculate the loss
                loss = torch.mean((rgb_map - tmpl_gt_sample) ** 2)
                total_loss += loss"""
                
                W, H = train_dataset.img_wh
                
                def prepocess_style_tensor(style_img_tensor):
                    style_h, style_w = style_img_tensor.shape[-2:]
                    #ic(style_h, style_w)
                    content_long_side = max([H, W])
                    if style_h > style_w:
                       new_h = content_long_side
                       new_w = int(content_long_side / style_h * style_w)
                    else:
                        new_w = content_long_side
                        new_h = int(content_long_side / style_w * style_h)
                
                    # Resize the style image
                    style_img_tensor = F.interpolate(style_img_tensor, size=(new_h, new_w), mode='bilinear', align_corners=False)
                
                    # Downscale by factor
                    downscale = 4
                    new_h = new_h // downscale
                    new_w = new_w // downscale
                    style_img_tensor = F.interpolate(style_img_tensor, size=(new_h, new_w), mode='bilinear', align_corners=False)

                    # Tile horizontally to match content width
                    num_tiles = int(torch.ceil(torch.tensor(W / new_w)).item())
                    style_img_tensor = style_img_tensor.repeat(1, 1, 1, num_tiles)  # [B, C, H, W * n]

                    # Crop to content width W
                    style_img_tensor = style_img_tensor[:, :, :, :W]  # [B, C, H, W]
                
                    return style_img_tensor
                
                
                def normalize_depth(depth_map):
                    return (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
                
                
                def standardize_depth(depth_map, epsilon=1e-6):
                    """
                    Standardizes a depth map (z-score)
                    """
                    mean = depth_map.mean()
                    std = depth_map.std()

                    if std < epsilon:
                        return torch.zeros_like(depth_map) # Avoid division by zero

                    standardized_map = (depth_map - mean) / std
                    return standardized_map 



                def temporal_consistency_loss(model, model_base,times_train, plane_name='density_line_time', device='cuda'):
                    loss = torch.tensor(0.0, device=device)
                    
                    # DEBUG: Check if time line planes are trainable
                    print(f"\n=== TEMPORAL LOSS DEBUG ===")
                    print(f"Plane name: {plane_name}")
                    
                    for i in range(3):
                        plane = getattr(model, plane_name)[i]
                        print(f"Plane {i} requires_grad: {plane.requires_grad}")
                        print(f"Plane {i} grad_fn: {plane.grad_fn}")
                        
                        # Check if any gradients exist before temporal loss
                        if plane.grad is not None:
                            print(f"Plane {i} has existing gradients: {plane.grad.abs().mean().item():.6f}")
                        else:
                            print(f"Plane {i} has no existing gradients")

                    print(f"time_trains shape: {times_train.shape}")
                    print(f"time_trains: {times_train}")
                    print(f"times_train min: {times_train.min()}, max: {times_train.max()}")

                    # # Map times_train (assumed in [-1, 1]) to indices [0, time_size-1]
                    # times_train_indices = ((times_train.squeeze() + 1) * 0.5 * (time_size - 1)).round().long().unique()
                    # times_train_indices = times_train_indices[times_train_indices > 0]
                            
                    for i in range(3):
                        # Get the full spatial and time sizes
                        spatial_size = getattr(model, plane_name)[i].shape[2]
                        time_size = getattr(model, plane_name)[i].shape[3]
                        print(f"Plane {i}: spatial_size={spatial_size}, time_size={time_size}")

                        # Get the full feature planes: shape (1, n_comp, spatial, time)
                        feat_stylized = getattr(model, plane_name)[i][0]      # (n_comp, spatial, time)
                        feat_base = getattr(model_base, plane_name)[i][0]     # (n_comp, spatial, time)
                    
                        # Compute differences for all t (except last)
                        d1 = feat_base[:, :, 1:] - feat_base[:, :, :-1]       # (n_comp, spatial, time-1)
                        d2 = feat_stylized[:, :, 1:] - feat_stylized[:, :, :-1]
                        loss += torch.mean((d1 - d2) ** 2)

                    print(f"Temporal loss value: {(loss / 3).item():.10f}")    
                    
                    return loss / 3


                def spatial_consistency_loss(model, model_base, plane_name='density_plane', device='cuda'):
                    """
                    Spatial consistency loss for spatial planes (xy, yz, zx).
                    Computes consistency between adjacent spatial positions.
                    """
                    loss = torch.tensor(0.0, device=device)
                    
                    print(f"\n=== SPATIAL LOSS DEBUG ===")
                    print(f"Plane name: {plane_name}")
                    
                    for i in range(3):
                        plane = getattr(model, plane_name)[i]
                        print(f"Plane {i} requires_grad: {plane.requires_grad}")
                        print(f"Plane {i} grad_fn: {plane.grad_fn}")
                        
                        # Check if any gradients exist before spatial loss
                        if plane.grad is not None:
                            print(f"Plane {i} has existing gradients: {plane.grad.abs().mean().item():.6f}")
                        else:
                            print(f"Plane {i} has no existing gradients")

                    for i in range(3):
                        # Get the spatial plane dimensions: shape (1, n_comp, height, width)
                        plane_shape = getattr(model, plane_name)[i].shape
                        height, width = plane_shape[2], plane_shape[3]
                        print(f"Plane {i}: height={height}, width={width}")

                        # Get the full feature planes: shape (1, n_comp, height, width)
                        feat_stylized = getattr(model, plane_name)[i][0]      # (n_comp, height, width)
                        feat_base = getattr(model_base, plane_name)[i][0]     # (n_comp, height, width)
                    
                        # Compute spatial differences along both dimensions
                        # Horizontal differences (along width dimension)
                        d1_h = feat_base[:, :, 1:] - feat_base[:, :, :-1]       # (n_comp, height, width-1)
                        d2_h = feat_stylized[:, :, 1:] - feat_stylized[:, :, :-1]
                        loss_h = torch.mean((d1_h - d2_h) ** 2)
                        
                        # Vertical differences (along height dimension) 
                        d1_v = feat_base[:, 1:, :] - feat_base[:, :-1, :]       # (n_comp, height-1, width)
                        d2_v = feat_stylized[:, 1:, :] - feat_stylized[:, :-1, :]
                        loss_v = torch.mean((d1_v - d2_v) ** 2)
                        
                        loss += (loss_h + loss_v) / 2  # Average horizontal and vertical losses

                    print(f"Spatial loss value: {(loss / 3).item():.10f}")    
                    
                    return loss / 3 


                def depth_separation_loss(rgb_pred, depth_map_gt, separation_weight=1.0, threshold=0.5):
                        """
                        Directly encourage foreground-background separation in the model
                        """
                        depth_norm = normalize_depth(depth_map_gt)
                        
                        # Create foreground/background masks
                        foreground_mask = (depth_norm < threshold).float()
                        background_mask = (depth_norm >= threshold).float()
                        
                        # Compute mean colors for foreground and background
                        if rgb_pred.dim() == 4:  # (1, 3, H, W)
                            rgb_flat = rgb_pred.squeeze(0).permute(1, 2, 0).view(-1, 3)  # (H*W, 3)
                            fg_mask_flat = foreground_mask.view(-1)  # (H*W,)
                            bg_mask_flat = background_mask.view(-1)  # (H*W,)
                        else:  # (H, W, 3)
                            rgb_flat = rgb_pred.view(-1, 3)  # (H*W, 3)
                            fg_mask_flat = foreground_mask.view(-1)  # (H*W,)
                            bg_mask_flat = background_mask.view(-1)  # (H*W,)
                        
                        # Mean colors for foreground and background
                        fg_mean = torch.sum(rgb_flat * fg_mask_flat.unsqueeze(1), dim=0) / (torch.sum(fg_mask_flat) + 1e-8)
                        bg_mean = torch.sum(rgb_flat * bg_mask_flat.unsqueeze(1), dim=0) / (torch.sum(bg_mask_flat) + 1e-8)
                        
                        # Encourage color separation between foreground and background
                        separation_loss = -torch.mean((fg_mean - bg_mean) ** 2)  # Negative because we want to maximize separation
                        
                        return separation_weight * separation_loss
                         

                
                
                # compute_image_loss(rgb_gt)
                def compute_image_loss(rgb_gt):
                    with torch.no_grad():
                        rgb_pred, _, depth_map, _, _ = renderer(
                            rays_train,
                            times_train,
                            model,
                            chunk=self.cfg.optim.batch_size,
                            N_samples=nSamples,
                            white_bg=white_bg,
                            ndc_ray=ndc_ray,
                            device=self.device,
                            is_train=False,
                        )
                        
                        _, _, depth_map_gt, _, _ = renderer(
                            rays_train,
                            times_train,
                            model_base,
                            chunk=self.cfg.optim.batch_size,
                            N_samples=nSamples,
                            white_bg=white_bg,
                            ndc_ray=ndc_ray,
                            device=self.device,
                            is_train=False,
                        )
                        
                        

                        rgb_pred = rgb_pred.view(H, W, 3).permute(2, 0, 1).unsqueeze(0).contiguous()
                        rgb_gt = rgb_gt.view(H, W, 3).permute(2, 0, 1).unsqueeze(0).contiguous().to(self.device)
                        rgb_pred_np = rgb_pred.cpu().numpy()
                        np.save(f"{self.logfolder}/rgb_pred.npy", rgb_pred_np)  
                        
                        depth_map = depth_map.view(H,W).contiguous()
                        depth_map_np = (depth_map).cpu().numpy()  
                        np.save(f"{self.logfolder}/depth_map.npy", depth_map_np)  
                        
                        
                        depth_map_gt = depth_map_gt.view(H,W).contiguous()
                        depth_map_gt_np = depth_map_gt.cpu().numpy()  
                        np.save(f"{self.logfolder}/depth_map_gt.npy", depth_map_gt_np) 
                        
                        
                    # Get style depth map using Zoe
                    style_image = Image.open(self.style_img_path).convert("RGB")
                    style_depth_tensor = self.zoe.infer_pil(style_image, output_type="tensor").to(self.device) 
                    style_depth_zoe = style_depth_tensor
                    
                   
                    # Resize zoe style image
                    style_depth_zoe = prepocess_style_tensor(style_depth_zoe.unsqueeze(0).unsqueeze(0))
                    style_depth_zoe_np = style_depth_zoe.cpu().numpy() 
                    np.save(f"{self.logfolder}/style_depth_zoe.npy", style_depth_zoe_np)  
                    
                

                    rgb_pred.requires_grad_(True)
                    depth_map.requires_grad_(True)
                    
                    # tv loss for rgb
                    w_variance = torch.mean(torch.pow(rgb_pred[:, :, :, :-1] - rgb_pred[:, :, :, 1:], 2))
                    h_variance = torch.mean(torch.pow(rgb_pred[:, :, :-1, :] - rgb_pred[:, :, 1:, :], 2))
                    img_tv_loss = 1.0 * (h_variance + w_variance) / 2.0
                    
                    # tv loss for depth map
                    depth_w_variance = torch.mean(torch.pow(depth_map[:, :-1] - depth_map[:, 1:], 2))
                    depth_h_variance = torch.mean(torch.pow(depth_map[:-1, :] - depth_map[1:, :], 2))
                    depth_tv_loss = 1.0 * (depth_h_variance + depth_w_variance) / 2.0
                    
                    if self.cfg.style.dataset_type == "dnerf":
                        if self.cfg.style.fast:
                            nn_loss, ws_loss,_, content_loss, nn_with_depth_loss, nn_only_depth_loss, gram_loss_depth, sinkkorn_loss_depth, sinkkorn_loss_all = nnfm_loss_fn(
                                outputs=F.interpolate(
                                    rgb_pred,
                                    size=None,
                                    scale_factor=0.5,
                                    mode="bilinear",
                                ),
                                styles=self.style_img.permute(2, 0, 1).unsqueeze(0),
                                outputs_depth = 1.0 - normalize_depth((depth_map + 0.01 * depth_noise)).unsqueeze(0).unsqueeze(0),
                                styles_depth = 1.0 - style_depth_zoe,
                                # outputs_depth = normalize_depth((depth_map).unsqueeze(0).unsqueeze(0)),
                                # styles_depth = normalize_depth(style_depth_zoe),
                                blocks=[2,],
                                loss_names=[ "nn_with_depth_loss", "content_loss"],
                                contents=F.interpolate(
                                    rgb_gt,
                                    size=None,
                                    scale_factor=0.5,
                                    mode="bilinear",
                                ),
                            )
                        else:
                            nn_loss, ws_loss,_, content_loss, nn_with_depth_loss, nn_only_depth_loss, gram_loss_depth, sinkkorn_loss_depth, sinkkorn_loss_all = nnfm_loss_fn(
                                outputs=rgb_pred,
                                styles=self.style_img.permute(2, 0, 1).unsqueeze(0),
                                outputs_depth = 1.0 - normalize_depth((depth_map + 0.01 * depth_noise)).unsqueeze(0).unsqueeze(0),
                                styles_depth = 1.0 - style_depth_zoe,
                                # outputs_depth = normalize_depth((depth_map).unsqueeze(0).unsqueeze(0)),
                                # styles_depth = normalize_depth(style_depth_zoe),
                                blocks=[2,],
                                loss_names=[ "nn_with_depth_loss", "content_loss"],
                                contents=rgb_gt,
                            )
                            
                    else:
                        if self.cfg.style.fast:
                            nn_loss, ws_loss,_, content_loss, nn_with_depth_loss, nn_only_depth_loss, gram_loss_depth, sinkkorn_loss_depth, sinkkorn_loss_all = nnfm_loss_fn(
                                outputs=F.interpolate(
                                    rgb_pred,
                                    size=None,
                                    scale_factor=0.5,
                                    mode="bilinear",
                                ),
                                styles=self.style_img.permute(2, 0, 1).unsqueeze(0),
                                outputs_depth = normalize_depth((depth_map).unsqueeze(0).unsqueeze(0)),
                                styles_depth = normalize_depth(style_depth_zoe),
                                blocks=[2,],
                                loss_names=[ "nn_with_depth_loss", "content_loss"],
                                contents=F.interpolate(
                                    rgb_gt,
                                    size=None,
                                    scale_factor=0.5,
                                    mode="bilinear",
                                ),
                            )
                        else:
                            nn_loss, ws_loss,_, content_loss, nn_with_depth_loss, nn_only_depth_loss, gram_loss_depth, sinkkorn_loss_depth, sinkkorn_loss_all = nnfm_loss_fn(
                                outputs=rgb_pred,
                                styles=self.style_img.permute(2, 0, 1).unsqueeze(0),
                                outputs_depth = normalize_depth((depth_map).unsqueeze(0).unsqueeze(0)),
                                styles_depth = normalize_depth(style_depth_zoe),
                                blocks=[2,],
                                loss_names=[ "nn_with_depth_loss", "content_loss"],
                                contents=rgb_gt,
                            )
                                

                    
                    # default: 0.005 * content_loss    
                    content_loss = 0.005 * content_loss
                    depth_content_loss = torch.mean((depth_map - depth_map_gt) ** 2)
                    depth_content_loss = depth_content_loss * 100

                    
                        
                    if self.cfg.style.dataset_type == "dnerf":
                        all_loss = nn_with_depth_loss 
                        #all_loss = nn_only_depth_loss + content_loss + img_tv_loss + 5*depth_tv_loss + 10*depth_content_loss
                        #all_loss = nn_only_depth_loss  + depth_content_loss 
                        #all_loss = nn_loss + 7*nn_only_depth_loss + content_loss + img_tv_loss + 5*depth_tv_loss + 10*depth_content_loss
                        
                    elif self.cfg.style.dataset_type == "nerfies":
                        all_loss = nn_with_depth_loss
                        #all_loss = nn_only_depth_loss + content_loss + img_tv_loss + 5*depth_tv_loss + depth_content_loss
                        #all_loss = nn_only_depth_loss  + depth_content_loss 
                        #all_loss = nn_loss + 7*nn_only_depth_loss + content_loss + img_tv_loss + 5*depth_tv_loss + 10*depth_content_loss
                        
                    else:   
                        all_loss = nn_with_depth_loss
                        #all_loss = nn_only_depth_loss + content_loss + img_tv_loss + 5*depth_tv_loss + depth_content_loss
                        #all_loss = nn_only_depth_loss  + depth_content_loss 
                        #all_loss = nn_loss + 7*nn_only_depth_loss + content_loss + img_tv_loss + 5*depth_tv_loss + 10*depth_content_loss
                        
                    #all_loss =  nn_loss + content_loss + img_tv_loss
                    loss_temporal_density = temporal_consistency_loss(model, model_base, times_train, plane_name='density_line_time', device=self.device)
                    loss_temporal_rgb = temporal_consistency_loss(model, model_base, times_train, plane_name='app_line_time', device=self.device)
                    loss_temporal = loss_temporal_density + loss_temporal_rgb
                    loss_temporal_weight = 1000000000

                    # Add spatial consistency loss
                    # loss_spatial_density = spatial_consistency_loss(model, model_base, plane_name='density_plane', device=self.device)
                    # loss_spatial_rgb = spatial_consistency_loss(model, model_base, plane_name='app_plane', device=self.device)
                    # loss_spatial = loss_spatial_density + loss_spatial_rgb
                    # loss_spatial_weight = 1000

                    # depth_sep_loss = depth_separation_loss(rgb_pred, depth_map_gt, separation_weight=0.1, threshold=0.7)

                    all_loss = all_loss + loss_temporal_weight * loss_temporal + depth_content_loss


                    # DEBUG: Check gradients after temporal loss is added
                    print(f"\n=== AFTER TEMPORAL LOSS ADDED ===")
                    print(f"content_loss value: {content_loss:.6f}")
                    print(f"depth_content_loss value: {depth_content_loss.item():.6f}")
                    print(f"nn_with_depth_loss value: {nn_with_depth_loss.item():.6f}")
                    #print(f"depth_separation_loss value: {depth_sep_loss.item():.6f}")
                    print(f"Total loss value: {all_loss.item():.6f}")
                    print(f"Total loss requires_grad: {all_loss.requires_grad}")
                    
                    # Check if time line planes have gradients after temporal loss
                    for i in range(3):
                        density_time_plane = model.density_line_time[i]
                        app_time_plane = model.app_line_time[i]
                        
                        print(f"Density time plane {i} requires_grad: {density_time_plane.requires_grad}")
                        print(f"App time plane {i} requires_grad: {app_time_plane.requires_grad}")
                        
                        if density_time_plane.grad is not None:
                            print(f"Density time plane {i} grad magnitude: {density_time_plane.grad.abs().mean().item():.6f}")
                        if app_time_plane.grad is not None:
                            print(f"App time plane {i} grad magnitude: {app_time_plane.grad.abs().mean().item():.6f}")



                    summary_writer.add_scalar("train/all_loss", loss_temporal_density.item(), global_step=iteration)

                    summary_writer.add_scalar("train/temporal_consistency_density", loss_temporal_density.item(), global_step=iteration)
                    summary_writer.add_scalar("train/temporal_consistency_rgb", loss_temporal_rgb.item(), global_step=iteration)
                    
                    all_loss.backward()



                    
                    # DEBUG: Check gradients after backward pass
                    print(f"\n=== AFTER BACKWARD PASS ===")
                    temporal_grads_exist = False
                    
                    for i in range(3):
                        density_time_plane = model.density_line_time[i]
                        app_time_plane = model.app_line_time[i]
                        
                        if density_time_plane.grad is not None:
                            grad_mag = density_time_plane.grad.abs().mean().item()
                            print(f"Density time plane {i} grad after backward: {grad_mag:.6f}")
                            if grad_mag > 1e-8:  # Check if gradient is significant
                                temporal_grads_exist = True
                        else:
                            print(f"Density time plane {i} no grad after backward")
                            
                        if app_time_plane.grad is not None:
                            grad_mag = app_time_plane.grad.abs().mean().item()
                            print(f"App time plane {i} grad after backward: {grad_mag:.6f}")
                            if grad_mag > 1e-8:  # Check if gradient is significant
                                temporal_grads_exist = True
                        else:
                            print(f"App time plane {i} no grad after backward")
                    
                    if temporal_grads_exist:
                        print("✅ TEMPORAL LOSS GRADIENTS ARE FLOWING!")
                    else:
                        print("❌ TEMPORAL LOSS GRADIENTS ARE NOT FLOWING (planes are frozen)")
                    
                    print("=" * 50)



                    
                    #rgb_pred_grad = 0
                    rgb_pred_grad = rgb_pred.grad.squeeze(0).permute(1, 2, 0).contiguous().clone().detach().view(-1, 3)
                    rgb_pred = rgb_pred.squeeze(0).permute(1, 2, 0).contiguous().clone().detach()
                    
                    #depth_map_grad = 0
                    depth_map_grad = depth_map.grad.view(-1).contiguous().clone().detach()
                    depth_map = depth_map.contiguous().clone().detach()
                    
                    
                    return rgb_pred, depth_map, rgb_pred_grad, depth_map_grad, all_loss, rgb_pred.requires_grad, depth_map.requires_grad, loss_temporal_density, loss_temporal_rgb
            else:
                raise ValueError('optim_type not supported.')


            # Calculate the learning rate decay factor
            if self.cfg.style.dataset_type == "neural3D_NDC":
                lr_factor = self.get_lr_decay_factor(iteration - 200000)
            elif self.cfg.style.dataset_type == "dnerf":
                lr_factor = self.get_lr_decay_factor(iteration - 10000)
            elif self.cfg.style.dataset_type == "nerfies":
                lr_factor = self.get_lr_decay_factor(iteration - 10000)  # Similar to dnerf

            # regularization
            # TV loss on the density planes
            if self.cfg.model.TV_weight_density > 0:
                TV_weight_density = lr_factor * self.cfg.model.TV_weight_density
                loss_tv = model.TV_loss_density(tvreg_s, tvreg_s_t) * TV_weight_density
                total_loss = total_loss + loss_tv
                summary_writer.add_scalar(
                    "train/reg_tv_density",
                    loss_tv.detach().item(),
                    global_step=iteration,
                )

            # TV loss on the appearance planes
            if self.cfg.model.TV_weight_app > 0:
                TV_weight_app = lr_factor * self.cfg.model.TV_weight_app
                loss_tv = model.TV_loss_app(tvreg_s, tvreg_s_t) * TV_weight_app
                total_loss = total_loss + loss_tv
                summary_writer.add_scalar(
                    "train/reg_tv_app", loss_tv.detach().item(), global_step=iteration
                )

            # L1 loss on the density planes
            if self.cfg.model.L1_weight_density > 0:
                L1_weight_density = lr_factor * self.cfg.model.L1_weight_density
                loss_l1 = model.L1_loss_density() * L1_weight_density
                total_loss = total_loss + loss_l1
                summary_writer.add_scalar(
                    "train/reg_l1_density",
                    loss_l1.detach().item(),
                    global_step=iteration,
                )

            # L1 loss on the appearance planes
            if self.cfg.model.L1_weight_app > 0:
                L1_weight_app = lr_factor * self.cfg.model.L1_weight_app
                loss_l1 = model.L1_loss_app() * L1_weight_app
                total_loss = total_loss + loss_l1
                summary_writer.add_scalar(
                    "train/reg_l1_app", loss_l1.detach().item(), global_step=iteration
                )

            # Loss on the rendered and gt depth maps.
            if self.cfg.model.depth_loss and self.cfg.model.depth_loss_weight > 0:
                depth_loss = (depth_map.unsqueeze(-1) - depth) ** 2
                mask = depth != 0
                depth_loss = (
                    torch.mean(depth_loss[mask]) * self.cfg.model.depth_loss_weight
                )
                total_loss += depth_loss
                summary_writer.add_scalar(
                    "train/depth_loss",
                    depth_loss.detach().item(),
                    global_step=iteration,
                )

            # Dist loss from Mip360 paper.
            if self.cfg.model.dist_loss and self.cfg.model.dist_loss_weight > 0:
                svals = (weights - model.near_far[0]) / (
                    model.near_far[1] - model.near_far[0]
                )
                dist_loss = (
                    compute_dist_loss(alphas_map[..., :-1], svals)
                    * self.cfg.model.dist_weight
                )
                total_loss += dist_loss
                summary_writer.add_scalar(
                    "train/dist_loss", dist_loss.detach().item(), global_step=iteration
                )

            total_loss *= 10
            optimizer.zero_grad()
            total_loss.backward()
            if optim_type == 'style':
                rgb_pred, depth_map, rgb_pred_grad, depth_map_grad, all_loss, rgb_pred_requires_grad, depth_map_requires_map, loss_temporal_density, loss_temporal_rgb = compute_image_loss(rgb_gt)
                for batch_start in range(0, H * W, self.cfg.optim.batch_size):
                    rgb_pred, alphas_map, depth_map, weights, uncertainty = renderer(
                        rays_train[batch_start:batch_start + self.cfg.optim.batch_size],
                        times_train[batch_start:batch_start + self.cfg.optim.batch_size],
                        model, chunk=self.cfg.optim.batch_size,
                        N_samples=nSamples, white_bg=white_bg, ndc_ray=ndc_ray, device=self.device, is_train=True)
                    if rgb_pred.requires_grad:
                        #print(f"updated rgb")
                        rgb_pred.backward(rgb_pred_grad[batch_start:batch_start + self.cfg.optim.batch_size], retain_graph=True)
                    if depth_map.requires_grad:
                        #print(f"updated depth")
                        depth_map.backward(depth_map_grad[batch_start:batch_start + self.cfg.optim.batch_size])             
            optimizer.step()

            try:
                loss = total_loss
                loss = loss.detach().item()
            except:
                loss = total_loss
                loss = loss
            PSNRs.append(-10.0 * np.log(loss) / np.log(10.0))
            summary_writer.add_scalar("train/PSNR", PSNRs[-1], global_step=iteration)
            summary_writer.add_scalar("train/mse", loss, global_step=iteration)
            
            # Print the current values of the losses.
            if iteration % self.cfg.systems.progress_refresh_rate == 0:
                pbar.set_description(
                    f"Iteration {iteration:05d}:"
                    + f" train_psnr = {float(np.mean(PSNRs)):.2f}"
                    + f" test_psnr = {float(np.mean(PSNRs_test)):.2f}"
                    + f" mse = {loss:.6f}"
                    + f" temp_cons = {loss_temporal_density.item():.6f}"
                    + f" temp_cons_rgb = {loss_temporal_rgb.item():.6f}"
                )
                PSNRs = []

            # Decay the learning rate.
            for param_group in optimizer.param_groups:
                param_group["lr"] = param_group["lr_org"] * lr_factor

            # Evaluation for every self.cfg.systems.vis_every steps.
            if (
                iteration % 100 == 0
            ):
                print("imgs_vis")
                PSNRs_test = evaluation(
                    test_dataset,
                    model,
                    self.cfg,
                    f"{self.logfolder}/imgs_vis/",
                    prefix=f"{iteration:06d}_",
                    white_bg=white_bg,
                    N_samples=nSamples,
                    ndc_ray=ndc_ray,
                    device=self.device,
                    compute_extra_metrics=False,
                )
                summary_writer.add_scalar(
                    "test/psnr", np.mean(PSNRs_test), global_step=iteration
                )

                torch.cuda.synchronize()

            # Calculate the emptiness voxel.
            if iteration in self.cfg.model.update_emptymask_list:
                if (
                    reso_cur[0] * reso_cur[1] * reso_cur[2] < 256**3
                ):  # update volume resolution
                    reso_mask = reso_cur
                model.updateEmptyMask(tuple(reso_mask))

            # Upsample the volume grid.
            if iteration in self.cfg.model.upsample_list:
                if self.cfg.model.upsampling_type == "aligned":
                    reso_cur = [reso_cur[i] * 2 - 1 for i in range(len(reso_cur))]
                else:
                    N_voxel = self.N_voxel_list.pop(0)
                    reso_cur = N_to_reso(
                        N_voxel, model.aabb, self.cfg.model.nonsquare_voxel
                    )
                time_grid = self.Time_grid_list.pop(0)
                nSamples = min(
                    self.cfg.model.nSamples,
                    cal_n_samples(reso_cur, self.cfg.model.step_ratio),
                )
                model.upsample_volume_grid(reso_cur, time_grid)

                grad_vars = model.get_optparam_groups(self.cfg.optim, 1.0)
                optimizer = torch.optim.Adam(
                    grad_vars, betas=(self.cfg.optim.beta1, self.cfg.optim.beta2)
                )
                
                
        