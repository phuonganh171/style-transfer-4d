import os

import imageio
import numpy as np
import torch
from pytorch_msssim import ms_ssim as MS_SSIM
from tqdm.auto import tqdm
import re

from hexplane.render.util.metric import rgb_lpips, rgb_ssim
from hexplane.render.util.util import visualize_depth_numpy
from torchmetrics.functional.image import image_gradients
import torch.nn.functional as F


''' def OctreeRender_trilinear_fast(
    rays,
    time,
    model,
    chunk=4096,
    N_samples=-1,
    ndc_ray=False,
    white_bg=True,
    is_train=False,
    device="cuda",
    need_deltas = True,
):
    """
    Batched rendering function.
    """
    rgbs, alphas, depth_maps, z_vals, deltas = [], [], [], [], []
    N_rays_all = rays.shape[0]
    for chunk_idx in range(N_rays_all // chunk + int(N_rays_all % chunk > 0)):
        rays_chunk = rays[chunk_idx * chunk : (chunk_idx + 1) * chunk].to(device)
        time_chunk = time[chunk_idx * chunk : (chunk_idx + 1) * chunk].to(device)

        rgb_map, depth_map, alpha_map, z_val_map, delta, bg_mask = model(
            rays_chunk,
            time_chunk,
            is_train=is_train,
            white_bg=white_bg,
            ndc_ray=ndc_ray,
            N_samples=N_samples,
        )
        
        # Apply masked bg to mask out the bg
        if white_bg:
            depth_map[bg_mask] = 0
            
        rgbs.append(rgb_map)
        depth_maps.append(depth_map)
        alphas.append(alpha_map)
        z_vals.append(z_val_map)
        if need_deltas: 
           deltas.append(delta)
    
    if need_deltas and delta is not None:
              return (
        torch.cat(rgbs),
        torch.cat(alphas),
        torch.cat(depth_maps),
        torch.cat(z_vals),
        None,
        torch.cat(deltas)
    )
               
    return (
        torch.cat(rgbs),
        torch.cat(alphas),
        torch.cat(depth_maps),
        torch.cat(z_vals),
        None,
        None
    ) '''
    

def OctreeRender_trilinear_fast(
    rays,
    time,
    model,
    chunk=4096,
    N_samples=-1,
    ndc_ray=False,
    white_bg=True,
    is_train=False,
    device="cuda",
):
    """
    Batched rendering function.
    """
    rgbs, alphas, depth_maps, z_vals, acc = [], [], [], [], []
    N_rays_all = rays.shape[0]
    for chunk_idx in range(N_rays_all // chunk + int(N_rays_all % chunk > 0)):
        rays_chunk = rays[chunk_idx * chunk : (chunk_idx + 1) * chunk].to(device)
        time_chunk = time[chunk_idx * chunk : (chunk_idx + 1) * chunk].to(device)
        # if chunk_idx == 0:
        #     print(f"\n[DEBUG] RENDER rays_chunk shape: {rays_chunk.shape}, min: {rays_chunk.min().item():.6f}, max: {rays_chunk.max().item():.6f}")
        
        rgb_map, depth_map, alpha_map, z_val_map, acc_map, _, _ = model(
            rays_chunk,
            time_chunk,
            is_train=is_train,
            white_bg=white_bg,
            ndc_ray=ndc_ray,
            N_samples=N_samples,
        )
        rgbs.append(rgb_map)
        depth_maps.append(depth_map)
        alphas.append(alpha_map)
        z_vals.append(z_val_map)
        acc.append(acc_map)
    return (
        torch.cat(rgbs),
        torch.cat(alphas),
        torch.cat(depth_maps),
        torch.cat(z_vals),
        torch.cat(acc),
    )
    

def compute_gradient_cosine_similarity(rgb_pred, depth_map):
    if rgb_pred.dim() == 3:
        rgb_pred = rgb_pred.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    if depth_map.dim() == 2:
        depth_map = depth_map.unsqueeze(0).unsqueeze(0)    # [1, 1, H, W]

    rgb_gx, rgb_gy = image_gradients(rgb_pred)
    depth_gx, depth_gy = image_gradients(depth_map)

    # Average RGB channels
    rgb_grad = torch.stack([
        rgb_gx.mean(1, keepdim=True),
        rgb_gy.mean(1, keepdim=True)
    ], dim=-1)  # [1, 1, H, W, 2]

    depth_grad = torch.stack([depth_gx, depth_gy], dim=-1)  # [1, 1, H, W, 2]

    rgb_grad_norm = F.normalize(rgb_grad, dim=-1, eps=1e-6)
    depth_grad_norm = F.normalize(depth_grad, dim=-1, eps=1e-6)

    cosine_sim = (rgb_grad_norm * depth_grad_norm).sum(dim=-1)  # [1, 1, H, W]
    return cosine_sim.mean().item()


@torch.no_grad()
def evaluation(
    test_dataset,
    model,
    cfg,
    savePath=None,
    N_vis=5,
    prefix="",
    N_samples=-1,
    white_bg=False,
    ndc_ray=False,
    compute_extra_metrics=True,
    device="cuda",
    color_tf=None,
):
    """
    Evaluate the model on the test rays and compute metrics.
    """
    PSNRs, rgb_maps, depth_maps, gt_depth_maps = [], [], [], []
    msssims, ssims, l_alex, l_vgg = [], [], [], []
    gradient_similarities = []
    os.makedirs(savePath, exist_ok=True)
    os.makedirs(savePath + "/rgbd", exist_ok=True)
    if cfg.style.dataset_type == "dnerf":
        os.makedirs(savePath + "/mask", exist_ok=True)

    try:
        tqdm._instances.clear()
    except Exception:
        pass
    
    
    
    # Compute start index
    start_idx = 0
    existing_indices = []
    pattern = re.compile(r"(\d+)\.png")
    for fname in os.listdir(savePath):
        match = pattern.fullmatch(fname)
    if match:
        existing_indices.append(int(match.group(1)))

    if existing_indices:
        start_idx = max(existing_indices) + 1
    else:
        start_idx = 0



    near_far = test_dataset.near_far
    img_eval_interval = 1 if N_vis < 0 else max(len(test_dataset) // N_vis, 1)
    idxs = list(range(start_idx, len(test_dataset), img_eval_interval))

    for idx in tqdm(idxs):
        data = test_dataset[idx]
        samples, gt_rgb, sample_times = data["rays"], data["rgbs"], data["time"]
        depth = None

        W, H = test_dataset.img_wh
        rays = samples.view(-1, samples.shape[-1])
        times = sample_times.view(-1, sample_times.shape[-1])
        rgb_map, _, depth_map, _, acc_map = OctreeRender_trilinear_fast(
            rays,
            times,
            model,
            chunk=4096,
            N_samples=N_samples,
            ndc_ray=ndc_ray,
            white_bg=white_bg,
            device=device,
        )
        rgb_map = rgb_map.clamp(0.0, 1.0)

        # if color_tf is not None:
        #     rgb_map = rgb_map.cpu()
        #     rgb_map = torch.cat([rgb_map, torch.ones_like(rgb_map[:, 0:1])], dim=1) @ color_tf[:3, :4].t()
        #     rgb_map = rgb_map.clamp(0.0, 1.0)

        rgb_map, depth_map, acc_map = (
            rgb_map.reshape(H, W, 3).cpu(),
            depth_map.reshape(H, W).cpu(),
            acc_map.reshape(H, W).cpu(),
        )

        # if color_tf is not None:
        #     rgb_map = rgb_map * acc_map.unsqueeze(-1)
        
        cos_sim = compute_gradient_cosine_similarity(rgb_map, depth_map)
        gradient_similarities.append(cos_sim)
        

        if cfg.style.dataset_type == "dnerf":
            mask = (acc_map.numpy() * 255).astype("uint8")

        depth_map, _ = visualize_depth_numpy(depth_map.numpy(), near_far)
        if "depth" in data.keys():
            depth = data["depth"]
            gt_depth, _ = visualize_depth_numpy(depth.numpy(), near_far)

        if len(test_dataset):
            gt_rgb = gt_rgb.view(H, W, 3)
            loss = torch.mean((rgb_map - gt_rgb) ** 2)
            PSNRs.append(-10.0 * np.log(loss.item()) / np.log(10.0))

            if compute_extra_metrics:
                ssim = rgb_ssim(rgb_map, gt_rgb, 1)
                ms_ssim = MS_SSIM(
                    rgb_map.permute(2, 0, 1).unsqueeze(0),
                    gt_rgb.permute(2, 0, 1).unsqueeze(0),
                    data_range=1,
                    size_average=True,
                )
                l_a = rgb_lpips(gt_rgb.numpy(), rgb_map.numpy(), "alex", device)
                l_v = rgb_lpips(gt_rgb.numpy(), rgb_map.numpy(), "vgg", device)
                ssims.append(ssim)
                msssims.append(ms_ssim)
                l_alex.append(l_a)
                l_vgg.append(l_v)

        rgb_map = (rgb_map.numpy() * 255).astype("uint8")
        gt_rgb_map = (gt_rgb.numpy() * 255).astype("uint8")

        if depth is not None:
            gt_depth_maps.append(gt_depth)
        rgb_maps.append(rgb_map)
        depth_maps.append(depth_map)
        if savePath is not None:
            imageio.imwrite(f"{savePath}/{prefix}{idx:03d}.png", rgb_map)
            #imageio.imwrite(f"{savePath}/{prefix}{idx:03d}_gt.png", gt_rgb_map)
            rgb_map = np.concatenate((rgb_map, depth_map), axis=1)
            imageio.imwrite(f"{savePath}/rgbd/{prefix}{idx:03d}.png", rgb_map)
            if cfg.style.dataset_type == "dnerf":
                imageio.imwrite(f"{savePath}/mask/{idx:03d}.png", mask)
            if depth is not None:
                rgb_map = np.concatenate((gt_rgb_map, gt_depth), axis=1)
                #imageio.imwrite(f"{savePath}/rgbd/{prefix}{idx:03d}_gt.png", rgb_map)

    imageio.mimwrite(
        f"{savePath}/{prefix}video.mp4",
        np.stack(rgb_maps),
        fps=30,
        # format="FFMPEG",
        quality=8,
    )
    imageio.mimwrite(
        f"{savePath}/{prefix}depthvideo.mp4",
        np.stack(depth_maps),
        # format="FFMPEG",
        fps=30,
        quality=8,
    )
    if depth is not None:
        imageio.mimwrite(
            f"{savePath}/{prefix}_gt_depthvideo.mp4",
            np.stack(gt_depth_maps),
            # format="FFMPEG",
            fps=30,
            quality=8,
        )
        
    if gradient_similarities:
        avg_cos_sim = sum(gradient_similarities) / len(gradient_similarities)
    with open(f"{savePath}/{prefix}gradient_cosine_similarity.txt", "w") as f:
        f.write(f"Average RGB-Depth Gradient Cosine Similarity: {avg_cos_sim:.6f}\n")
            

    if PSNRs:
        psnr = np.mean(np.asarray(PSNRs))
        if compute_extra_metrics:
            ssim = np.mean(np.asarray(ssims))
            msssim = np.mean(np.asarray(msssims))
            l_a = np.mean(np.asarray(l_alex))
            l_v = np.mean(np.asarray(l_vgg))
            with open(f"{savePath}/{prefix}mean.txt", "w") as f:
                f.write(
                    f"PSNR: {psnr}, SSIM: {ssim}, MS-SSIM: {msssim}, LPIPS_a: {l_a}, LPIPS_v: {l_v}\n"
                )
                print(
                    f"PSNR: {psnr}, SSIM: {ssim}, MS-SSIM: {msssim}, LPIPS_a: {l_a}, LPIPS_v: {l_v}\n"
                )
                for i in range(len(PSNRs)):
                    f.write(
                        f"Index {i}, PSNR: {PSNRs[i]}, SSIM: {ssims[i]}, MS-SSIM: {msssim}, LPIPS_a: {l_alex[i]}, LPIPS_v: {l_vgg[i]}\n"
                    )
        else:
            with open(f"{savePath}/{prefix}mean.txt", "w") as f:
                f.write(f"PSNR: {psnr} \n")
                print(f"PSNR: {psnr} \n")
                for i in range(len(PSNRs)):
                    f.write(f"Index {i}, PSNR: {PSNRs[i]}\n")
                                  

    return PSNRs    


@torch.no_grad()
def evaluation_path(
    test_dataset,
    model,
    cfg,
    savePath=None,
    N_vis=5,
    prefix="",
    N_samples=-1,
    white_bg=False,
    ndc_ray=False,
    compute_extra_metrics=True,
    device="cuda",
    color_tf=None,
):
    """
    Evaluate the model on the valiation rays.
    """
    rgb_maps, depth_maps = [], []
    gradient_similarities = []
    os.makedirs(savePath, exist_ok=True)
    os.makedirs(savePath + "/rgbd", exist_ok=True)
    if cfg.style.dataset_type == "dnerf":
        os.makedirs(savePath + "/mask", exist_ok=True)

    try:
        tqdm._instances.clear()
    except Exception:
        pass

    near_far = test_dataset.near_far
    val_rays, val_times = test_dataset.get_val_rays()

    for idx in tqdm(range(val_times.shape[0])):
        W, H = test_dataset.img_wh
        rays = val_rays[idx]
        time = val_times[idx]
        time = time.expand(rays.shape[0], 1)
        rgb_map, _, depth_map, _, acc_map = OctreeRender_trilinear_fast(
            rays,
            time,
            model,
            chunk=8192,
            N_samples=N_samples,
            ndc_ray=ndc_ray,
            white_bg=white_bg,
            device=device,
        )
        rgb_map = rgb_map.clamp(0.0, 1.0)

        # if color_tf is not None:
        #     rgb_map = rgb_map.cpu()
        #     rgb_map = torch.cat([rgb_map, torch.ones_like(rgb_map[:, 0:1])], dim=1) @ color_tf[:3, :4].t()
        #     rgb_map = rgb_map.clamp(0.0, 1.0)

        rgb_map, depth_map, acc_map = (
            rgb_map.reshape(H, W, 3).cpu(),
            depth_map.reshape(H, W).cpu(),
            acc_map.reshape(H, W).cpu(),
        )

        # if color_tf is not None:
        #     rgb_map = rgb_map * acc_map.unsqueeze(-1)
        
        cos_sim = compute_gradient_cosine_similarity(rgb_map, depth_map)
        gradient_similarities.append(cos_sim)
        

        if cfg.style.dataset_type == "dnerf":
            mask = (acc_map.numpy() * 255).astype("uint8")

        depth_map, _ = visualize_depth_numpy(depth_map.numpy(), near_far)

        rgb_map = (rgb_map.numpy() * 255).astype("uint8")

        rgb_maps.append(rgb_map)
        depth_maps.append(depth_map)
        if savePath is not None:
            imageio.imwrite(f"{savePath}/{prefix}{idx:03d}.png", rgb_map)
            rgb_map = np.concatenate((rgb_map, depth_map), axis=1)
            imageio.imwrite(f"{savePath}/rgbd/{prefix}{idx:03d}.png", rgb_map)
            if cfg.style.dataset_type == "dnerf":
                imageio.imwrite(f"{savePath}/mask/{idx:03d}.png", mask)

    imageio.mimwrite(
        f"{savePath}/{prefix}video.mp4", np.stack(rgb_maps), fps=30, quality=8
    )
    imageio.mimwrite(
        f"{savePath}/{prefix}depthvideo.mp4", np.stack(depth_maps), fps=30, quality=8
    )
    
    if gradient_similarities:
        avg_cos_sim = sum(gradient_similarities) / len(gradient_similarities)
    with open(f"{savePath}/{prefix}gradient_cosine_similarity.txt", "w") as f:
        f.write(f"Average RGB-Depth Gradient Cosine Similarity: {avg_cos_sim:.6f}\n")

    return 0


@torch.no_grad()
def evaluation_specific_pose(
    test_dataset,
    model,
    cfg,
    savePath=None,
    N_vis=5,
    prefix="",
    N_samples=-1,
    white_bg=False,
    ndc_ray=False,
    compute_extra_metrics=True,
    device="cuda",
    color_tf=None,
):
    """
    Evaluate the model on the valiation rays.
    """
    rgb_maps, depth_maps = [], []
    gradient_similarities = []
    os.makedirs(savePath, exist_ok=True)
    os.makedirs(savePath + "/rgbd", exist_ok=True)
    if cfg.style.dataset_type == "dnerf":
        os.makedirs(savePath + "/mask", exist_ok=True)

    try:
        tqdm._instances.clear()
    except Exception:
        pass
    ################################
    # get specific pose
    specific_poses = cfg.style.tmpl_idx_test
    ################################
    near_far = test_dataset.near_far
    # val_rays, val_times = test_dataset.get_val_rays()
    val_rays, val_times = test_dataset.get_specific_pose_rays(specific_poses)

    for idx in tqdm(range(val_times.shape[0])):
        W, H = test_dataset.img_wh
        rays = val_rays[idx]
        time = val_times[idx]
        time = time.expand(rays.shape[0], 1)
        rgb_map, _, depth_map, _, acc_map = OctreeRender_trilinear_fast(
            rays,
            time,
            model,
            chunk=8192,
            N_samples=N_samples,
            ndc_ray=ndc_ray,
            white_bg=white_bg,
            device=device,
        )
        rgb_map = rgb_map.clamp(0.0, 1.0)

        # if color_tf is not None:
        #     rgb_map = rgb_map.cpu()
        #     rgb_map = torch.cat([rgb_map, torch.ones_like(rgb_map[:, 0:1])], dim=1) @ color_tf[:3, :4].t()
        #     rgb_map = rgb_map.clamp(0.0, 1.0)

        rgb_map, depth_map, acc_map = (
            rgb_map.reshape(H, W, 3).cpu(),
            depth_map.reshape(H, W).cpu(),
            acc_map.reshape(H, W).cpu(),
        )

        # if color_tf is not None:
        #     rgb_map = rgb_map * acc_map.unsqueeze(-1)
        
        cos_sim = compute_gradient_cosine_similarity(rgb_map, depth_map)
        gradient_similarities.append(cos_sim)
        

        if cfg.style.dataset_type == "dnerf":
            mask = (acc_map.numpy() * 255).astype("uint8")

        depth_map, _ = visualize_depth_numpy(depth_map.numpy(), near_far)

        rgb_map = (rgb_map.numpy() * 255).astype("uint8")

        rgb_maps.append(rgb_map)
        depth_maps.append(depth_map)
        if savePath is not None:
            if cfg.style.scene_name == "lego":
                imageio.imwrite(f"{savePath}/{prefix}{idx}.png", rgb_map)
                rgb_map = np.concatenate((rgb_map, depth_map), axis=1)
                imageio.imwrite(f"{savePath}/rgbd/{prefix}{idx}.png", rgb_map)
            else:
                imageio.imwrite(f"{savePath}/{prefix}{idx:03d}.png", rgb_map)
                rgb_map = np.concatenate((rgb_map, depth_map), axis=1)
                imageio.imwrite(f"{savePath}/rgbd/{prefix}{idx:03d}.png", rgb_map)
            if cfg.style.dataset_type == "dnerf":
                imageio.imwrite(f"{savePath}/mask/{idx:03d}.png", mask)

    imageio.mimwrite(
        f"{savePath}/{prefix}video.mp4", np.stack(rgb_maps), fps=30, quality=8
    )
    imageio.mimwrite(
        f"{savePath}/{prefix}depthvideo.mp4", np.stack(depth_maps), fps=30, quality=8
    )
    
    if gradient_similarities:
        avg_cos_sim = sum(gradient_similarities) / len(gradient_similarities)
    with open(f"{savePath}/{prefix}gradient_cosine_similarity.txt", "w") as f:
        f.write(f"Average RGB-Depth Gradient Cosine Similarity: {avg_cos_sim:.6f}\n")
    

    return 0


@torch.no_grad()
def evaluation_specific_time(
    test_dataset,
    model,
    cfg,
    savePath=None,
    N_vis=5,
    prefix="",
    N_samples=-1,
    white_bg=False,
    ndc_ray=False,
    compute_extra_metrics=True,
    device="cuda",
    color_tf=None,
):
    """
    Evaluate the model on the valiation rays.
    """
    rgb_maps, depth_maps = [], []
    gradient_similarities = []
    os.makedirs(savePath, exist_ok=True)
    os.makedirs(savePath + "/rgbd", exist_ok=True)
    if cfg.style.dataset_type == "dnerf":
        os.makedirs(savePath + "/mask", exist_ok=True)

    try:
        tqdm._instances.clear()
    except Exception:
        pass

    near_far = test_dataset.near_far
    val_rays, val_times = test_dataset.get_val_rays()

    sample_times = torch.FloatTensor([(0.5) * 2.0 - 1.0]) * test_dataset.time_scale
    val_times = sample_times.expand(val_times.shape[0], 1)

    for idx in tqdm(range(val_times.shape[0])):
        W, H = test_dataset.img_wh
        rays = val_rays[idx]
        time = val_times[idx]
        time = time.expand(rays.shape[0], 1)
        rgb_map, _, depth_map, _, acc_map = OctreeRender_trilinear_fast(
            rays,
            time,
            model,
            chunk=8192,
            N_samples=N_samples,
            ndc_ray=ndc_ray,
            white_bg=white_bg,
            device=device,
        )
        rgb_map = rgb_map.clamp(0.0, 1.0)

        # if color_tf is not None:
        #     rgb_map = rgb_map.cpu()
        #     rgb_map = torch.cat([rgb_map, torch.ones_like(rgb_map[:, 0:1])], dim=1) @ color_tf[:3, :4].t()
        #     rgb_map = rgb_map.clamp(0.0, 1.0)

        rgb_map, depth_map, acc_map = (
            rgb_map.reshape(H, W, 3).cpu(),
            depth_map.reshape(H, W).cpu(),
            acc_map.reshape(H, W).cpu(),
        )

        # if color_tf is not None:
        #     rgb_map = rgb_map * acc_map.unsqueeze(-1)
        
        cos_sim = compute_gradient_cosine_similarity(rgb_map, depth_map)
        gradient_similarities.append(cos_sim)
        

        if cfg.style.dataset_type == "dnerf":
            mask = (acc_map.numpy() * 255).astype("uint8")

        depth_map, _ = visualize_depth_numpy(depth_map.numpy(), near_far)

        rgb_map = (rgb_map.numpy() * 255).astype("uint8")

        rgb_maps.append(rgb_map)
        depth_maps.append(depth_map)
        if savePath is not None:
            imageio.imwrite(f"{savePath}/{prefix}{idx:03d}.png", rgb_map)
            rgb_map = np.concatenate((rgb_map, depth_map), axis=1)
            imageio.imwrite(f"{savePath}/rgbd/{prefix}{idx:03d}.png", rgb_map)
            if cfg.style.dataset_type == "dnerf":
                imageio.imwrite(f"{savePath}/mask/{idx:03d}.png", mask)

    imageio.mimwrite(
        f"{savePath}/{prefix}video.mp4", np.stack(rgb_maps), fps=30, quality=8
    )
    imageio.mimwrite(
        f"{savePath}/{prefix}depthvideo.mp4", np.stack(depth_maps), fps=30, quality=8
    )
    
    if gradient_similarities:
        avg_cos_sim = sum(gradient_similarities) / len(gradient_similarities)
    with open(f"{savePath}/{prefix}gradient_cosine_similarity.txt", "w") as f:
        f.write(f"Average RGB-Depth Gradient Cosine Similarity: {avg_cos_sim:.6f}\n")

    return 0