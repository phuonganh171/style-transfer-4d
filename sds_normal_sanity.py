import os
import torch
import numpy as np
import torch.nn.functional as F
from omegaconf import OmegaConf
from diffusers import StableDiffusionPipeline, DDIMScheduler

from config.config import Config
from hexplane.model import init_model
from hexplane.dataloader import get_train_dataset, get_test_dataset
from hexplane.render.render import OctreeRender_trilinear_fast as renderer

import random
from collections import defaultdict

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mean_std(vals):
    arr = np.array(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def build_fixed_schedule(train_dataset, num_steps, K, rays_per_view, seed):
    rng = np.random.RandomState(seed)
    schedule = []
    for _ in range(num_steps):
        step_items = []
        for _ in range(K):
            img_id = int(rng.randint(0, len(train_dataset)))
            data = train_dataset[img_id]
            n_rays = data["rays"].view(-1, data["rays"].shape[-1]).shape[0]
            m = min(rays_per_view, n_rays)
            ray_idx = rng.choice(n_rays, size=m, replace=False)
            step_items.append((img_id, ray_idx.astype(np.int64)))
        schedule.append(step_items)
    return schedule


@torch.no_grad()
def debug_prompt_sensitivity(sds, device="cuda"):
    pA = "angular cubist fragmented geometric surfaces, normal map"
    pB = "smooth organic curved flowing surfaces, normal map"

    eA = sds.encode_text(pA)
    eB = sds.encode_text(pB)

    print("type A/B:", type(pA), type(pB))
    print("emb shape:", eA.shape, eB.shape)
    print("emb mean abs diff:", (eA - eB).abs().mean().item())

    # fixed latent/noise/t so only prompt changes
    lat = torch.randn(1, 4, 64, 64, device=device, dtype=torch.float16)
    t = torch.tensor([500], device=device, dtype=torch.long)
    noise = torch.randn_like(lat)
    noisy = sds.scheduler.add_noise(lat, noise, t)

    def eps_hat(emb):
        inp = torch.cat([noisy, noisy], dim=0)
        tt = torch.cat([t, t], dim=0)
        eps = sds.unet(inp, tt, encoder_hidden_states=emb).sample
        eu, ec = eps.chunk(2, dim=0)
        return eu + sds.guidance_scale * (ec - eu)

    hA = eps_hat(eA)
    hB = eps_hat(eB)
    print("eps_hat mean abs diff:", (hA - hB).abs().mean().item())


def depth_to_normal(depth_hw):
    """
    depth_hw: [H, W], differentiable
    return: [1, 3, H, W] in [0, 1]
    """
    dzdx = torch.zeros_like(depth_hw)
    dzdy = torch.zeros_like(depth_hw)
    dzdx[:, :-1] = depth_hw[:, 1:] - depth_hw[:, :-1]
    dzdy[:-1, :] = depth_hw[1:, :] - depth_hw[:-1, :]

    n = torch.stack([-dzdx, -dzdy, torch.ones_like(depth_hw)], dim=0)  # [3,H,W]
    n = F.normalize(n, dim=0, eps=1e-6)
    n_rgb = (n + 1.0) * 0.5
    return n_rgb.unsqueeze(0)  # [1,3,H,W]


class SDSNormal:
    def __init__(self, device="cuda", model_id="runwayml/stable-diffusion-v1-5"):
        self.device = device
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id, torch_dtype=torch.float16
        ).to(device)

        self.vae = self.pipe.vae.eval()
        self.unet = self.pipe.unet.eval()
        self.text_encoder = self.pipe.text_encoder.eval()
        self.tokenizer = self.pipe.tokenizer
        self.scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")

        self.min_step, self.max_step = 50, 950
        self.guidance_scale = 30.0

        self.pipe.enable_attention_slicing("max")
        # try:
        #     self.pipe.enable_xformers_memory_efficient_attention()
        # except Exception:
        #     pass

        del self.pipe
        torch.cuda.empty_cache()
        
        self.vae.to(dtype=torch.float32)

        for m in [self.vae, self.unet, self.text_encoder]:
            for p in m.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def encode_text(self, prompt):
        tok = self.tokenizer(
            ["", prompt],
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        emb = self.text_encoder(tok)[0]  # [2,77,C]
        return emb

    def sds_loss(self, normal_rgb, prompt, generator=None):
        # normal_rgb [1,3,H,W] in [0,1]
        x = F.interpolate(normal_rgb.contiguous().float(), (512, 512), mode="bilinear", align_corners=False)
        x = 2 * x - 1  # [-1,1]
        
        with torch.autocast(device_type="cuda", enabled=False):
            posterior = self.vae.encode(x)
            latents = posterior.latent_dist.mean * 0.18215


        #latents = self.vae.encode(x.half()).latent_dist.sample()
        #latents = latents * 0.18215
        latents_unet = latents.to(dtype=self.unet.dtype)  # usually fp16

        t = torch.randint(
        self.min_step, self.max_step, (1,),
        device=self.device, generator=generator).long()
        
        if generator is None:
            noise = torch.randn_like(latents_unet)
        else:
            noise = torch.randn(
                latents_unet.shape,
                device=latents_unet.device,
                dtype=latents_unet.dtype,
                generator=generator,
            )
        noisy = self.scheduler.add_noise(latents_unet, noise, t)

        emb = self.encode_text(prompt)
        noisy_in = torch.cat([noisy.detach(), noisy.detach()], dim=0)
        t_in = torch.cat([t, t], dim=0)

        with torch.no_grad():
            eps = self.unet(noisy_in, t_in, encoder_hidden_states=emb).sample

        eps_u, eps_c = eps.chunk(2, dim=0)
        eps_hat = eps_u + self.guidance_scale * (eps_c - eps_u)

        w = (1 - self.scheduler.alphas_cumprod[t]).view(1, 1, 1, 1).to(latents_unet.dtype)
        grad = (w * (eps_hat - noise)).to(latents.dtype) 

        target = (latents - grad).detach()
        loss = 0.5 * F.mse_loss(latents, target, reduction="mean")
        return loss


def pick_geom_params(model, mode="density_line_time"):
    """
    mode:
      - "time_only": density_line_time
      - "density_full": density_line_time + density_plane
      - "density_full_plus_basis": density_line_time + density_plane + density_basis_mat
    """
    if hasattr(model, "deformation"):
        return list(model.deformation.parameters()), "deformation"

    if mode == "time_only":
        params = list(model.density_line_time)
        name = "density_line_time"
    elif mode == "density_full":
        params = list(model.density_line_time) + list(model.density_plane)
        name = "density_line_time+density_plane"
    elif mode == "density_full_plus_basis":
        params = (
            list(model.density_line_time)
            + list(model.density_plane)
            + list(model.density_basis_mat.parameters())
        )
        name = "density_line_time+density_plane+density_basis_mat"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return params, name



import copy
import numpy as np
import torch

def run_single_prompt(model, train_dataset, cfg, device, n_samples, white_bg, ndc_ray,
                      prompt, tag, num_steps=200, save_every=25, param_mode="density_full_plus_basis", seed=0, schedule=None):
    model.train()
    sds = SDSNormal(device=device)
    
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1234)
    
    #debug_prompt_sensitivity(sds, device=device)

    params, pname = pick_geom_params(model, mode=param_mode)

    if param_mode == "time_only":
        lr = 1e-3
    elif param_mode == "density_full":
        lr = 5e-4
    else:  # density_full_plus_basis
        lr = 2e-4

    optim = torch.optim.Adam(params, lr=lr)

    data = train_dataset[0]
    rays_train = data["rays"].view(-1, data["rays"].shape[-1]).to(device)
    times_train = data["time"].view(-1, data["time"].shape[-1]).to(device)
    W, H = train_dataset.img_wh

    def one_step(step_idx):
        optim.zero_grad()
        
        total_loss_val = 0.0
        grad_norm = 0.0
        last_depth = None
        
        if schedule is None:
            K = 3
            ids = torch.randint(0, len(train_dataset), (K,)).tolist()
            step_items = []
            for img_id in ids:
                data = train_dataset[img_id]
                n_rays = data["rays"].view(-1, data["rays"].shape[-1]).shape[0]
                m = min(n_rays, 65536)
                ray_idx = torch.randperm(n_rays)[:m].cpu().numpy()
                step_items.append((img_id, ray_idx))
        else:
            step_items = schedule[step_idx]

        n_items = len(step_items)
        for img_id, ray_idx in step_items:
            data = train_dataset[img_id]
            rays = data["rays"].view(-1, data["rays"].shape[-1]).to(device)
            times = data["time"].view(-1, data["time"].shape[-1]).to(device)

            idx_t = torch.as_tensor(ray_idx, device=device, dtype=torch.long)
            rays = rays[idx_t]
            times = times[idx_t]

            _, _, depth, _, _ = renderer(
                rays, times, model,
                chunk=cfg.optim.batch_size,
                N_samples=n_samples,
                white_bg=white_bg,
                ndc_ray=ndc_ray,
                device=device,
                is_train=True,
            )

            side = int((depth.numel()) ** 0.5)
            depth_hw = depth[: side * side].view(side, side)

            normal = depth_to_normal(depth_hw)
            loss_i = sds.sds_loss(normal, prompt, generator=gen)
            (loss_i / n_items).backward()
            total_loss_val += loss_i.item()
            last_depth = depth_hw.detach().cpu().numpy()

            del depth, depth_hw, normal, loss_i, rays, times, idx_t
            torch.cuda.empty_cache()

        for p in params:
            if p.grad is not None:
                grad_norm += p.grad.detach().abs().mean().item()

        optim.step()
        return total_loss_val / n_items, grad_norm, last_depth

    print(f"[{tag}] Optimizing {pname} with prompt: {prompt}")

    os.makedirs("debug_sds_normal", exist_ok=True)

    depth0 = None
    depthT = None
    for i in range(num_steps):
        loss, grad, depth_np = one_step(i)
        if i == 0:
            depth0 = depth_np.copy()
            np.save(f"debug_sds_normal/depth_{tag}_000.npy", depth0)
        if i % save_every == 0:
            np.save(f"debug_sds_normal/depth_{tag}_{i:03d}.npy", depth_np)
        if i == num_steps - 1:
            depthT = depth_np.copy()
            np.save(f"debug_sds_normal/depth_{tag}_final.npy", depthT)

        #print(f"[{tag}][{i:03d}] loss={loss:.4f}, grad={grad:.6e}")

    return depth0, depthT


def rel_l1(a, b):
    return np.mean(np.abs(a - b)) / (np.mean(np.abs(a)) + 1e-8)


def build_eval_ids(train_dataset):
    n = len(train_dataset)
    # 9 deterministic IDs across dataset
    return np.linspace(0, n - 1, 9, dtype=int).tolist()


def render_eval_depths(model, train_dataset, eval_ids, cfg, n_samples, white_bg, ndc_ray, device):
    model.eval()
    W, H = train_dataset.img_wh
    outs = []
    with torch.no_grad():
        for img_id in eval_ids:
            data = train_dataset[img_id]
            rays = data["rays"].view(-1, data["rays"].shape[-1]).to(device)
            times = data["time"].view(-1, data["time"].shape[-1]).to(device)

            _, _, depth, _, _ = renderer(
                rays, times, model,
                chunk=cfg.optim.batch_size, N_samples=n_samples,
                white_bg=white_bg, ndc_ray=ndc_ray, device=device, is_train=False
            )
            outs.append(depth.view(H, W).cpu().numpy())
    return outs


def rel_l1_stack(a_list, b_list):
    vals = []
    for a, b in zip(a_list, b_list):
        vals.append(np.mean(np.abs(a - b)) / (np.mean(np.abs(a)) + 1e-8))
    return float(np.mean(vals))


def run_prompt_separation_test(
    base_model,
    train_dataset,
    cfg,
    device,
    n_samples,
    white_bg,
    ndc_ray,
    param_mode="density_full_plus_basis",
    num_steps=200,
    seed=0,
    run_name="run",
    prompt_a="hard-surface angular faceted geometry, sharp edges, planar surfaces, low curvature",
    prompt_b="smooth organic blob-like geometry, rounded surfaces, high continuity, no sharp edges",
):
    
    set_global_seed(seed)
    eval_ids = build_eval_ids(train_dataset)
    schedule = build_fixed_schedule(train_dataset, num_steps, K=3, rays_per_view=65536, seed=seed)

    # Clone from same initialization
    model_a = copy.deepcopy(base_model).to(device)
    model_b = copy.deepcopy(base_model).to(device)

    a0, aT = run_single_prompt(
        model_a, train_dataset, cfg, device, n_samples, white_bg, ndc_ray,
        prompt=prompt_a, tag=f"{run_name}_A",
        param_mode=param_mode,
        num_steps=num_steps,
        save_every=25,
        seed=seed,
        schedule=schedule,
    )
    b0, bT = run_single_prompt(
        model_b, train_dataset, cfg, device, n_samples, white_bg, ndc_ray,
        prompt=prompt_b, tag=f"{run_name}_B",
        param_mode=param_mode,
        num_steps=num_steps,
        save_every=25,
        seed=seed,
        schedule=schedule,
    )

    drift_A = rel_l1(a0, aT)
    drift_B = rel_l1(b0, bT)
    final_diff = rel_l1(aT, bT)
    avg_drift = 0.5 * (drift_A + drift_B)
    separability = final_diff / (avg_drift + 1e-8)
    
    base_eval = render_eval_depths(base_model, train_dataset, eval_ids, cfg, n_samples, white_bg, ndc_ray, device)
    a_eval = render_eval_depths(model_a, train_dataset, eval_ids, cfg, n_samples, white_bg, ndc_ray, device)
    b_eval = render_eval_depths(model_b, train_dataset, eval_ids, cfg, n_samples, white_bg, ndc_ray, device)

    drift_A_eval = rel_l1_stack(base_eval, a_eval)
    drift_B_eval = rel_l1_stack(base_eval, b_eval)
    final_diff_eval = rel_l1_stack(a_eval, b_eval)
    sep_eval = final_diff_eval / (0.5 * (drift_A_eval + drift_B_eval) + 1e-8)

    print("\n=== Prompt Separation Metrics ==================")
    print(f"mode={param_mode}, seed={seed}, run={run_name}")
    print(f"prompts: A='{prompt_a}' | B='{prompt_b}'")

    print("[train snapshot]")
    print(f"  A drift: {drift_A:.6f}")
    print(f"  B drift: {drift_B:.6f}")
    print(f"  A-B final diff: {final_diff:.6f}")
    print(f"  separability: {separability:.3f}")

    print("[fixed eval 3x3]")
    print(f"  A drift eval: {drift_A_eval:.6f}")
    print(f"  B drift eval: {drift_B_eval:.6f}")
    print(f"  A-B final diff eval: {final_diff_eval:.6f}")
    print(f"  separability eval: {sep_eval:.3f}")
    print("===============================================\n")

    return {
        "drift_A": drift_A,
        "drift_B": drift_B,
        "final_diff": final_diff,
        "separability": separability,
        "drift_A_eval": drift_A_eval,
        "drift_B_eval": drift_B_eval,
        "final_diff_eval": final_diff_eval,
        "sep_eval": sep_eval,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float32)

    # Same cfg pattern as train_style.py
    base_cfg = OmegaConf.structured(Config())
    cli_cfg = OmegaConf.from_cli()
    base_yaml_path = base_cfg.get("config", None)
    yaml_path = cli_cfg.get("config", None)

    if yaml_path is not None:
        yaml_cfg = OmegaConf.load(yaml_path)
    elif base_yaml_path is not None:
        yaml_cfg = OmegaConf.load(base_yaml_path)
    else:
        yaml_cfg = OmegaConf.create()

    cfg = OmegaConf.merge(base_cfg, yaml_cfg, cli_cfg)

    assert os.path.isfile(cfg.systems.ckpt), "Please set systems.ckpt to pretrained checkpoint"

    # Important for this test: avoid huge ray chunks if OOM
    # You can override in CLI: optim.batch_size=8192 (or smaller)
    train_dataset = get_train_dataset(cfg, is_stack=True)
    test_dataset = get_test_dataset(cfg, is_stack=True)

    ndc_ray = train_dataset.ndc_ray
    white_bg = test_dataset.white_bg
    near_far = test_dataset.near_far
    aabb = train_dataset.scene_bbox.to(device)

    model, reso_cur = init_model(cfg, aabb, near_far, device)
    model.add_fix_density_attr()
    model.turn_off_viewdep()

    n_samples = min(cfg.model.nSamples, 128)  # safer default for sanity
    # run_sanity(model, train_dataset, cfg, device, n_samples, white_bg, ndc_ray)
    
    def run_ablation_suite(base_model, train_dataset, cfg, device, n_samples, white_bg, ndc_ray):
        
        prompt_a="angular cubist fragmented geometric surfaces, normal map"
        prompt_b="smooth organic curved flowing surfaces, normal map"
        
        mode = "density_full_plus_basis"
        seeds = [0, 1, 2]
        
        results = defaultdict(list)

        for seed in seeds:
            print(f"\n===== Ablation mode: density_full_plus_basis =====")
            
            m_aa = run_prompt_separation_test(
                        base_model=base_model,
                        train_dataset=train_dataset,
                        cfg=cfg,
                        device=device,
                        n_samples=n_samples,
                        white_bg=white_bg,
                        ndc_ray=ndc_ray,
                        param_mode=mode,
                        num_steps=500,
                        seed=seed,
                        run_name=f"{mode}_s{seed}_AA",
                        prompt_a=prompt_a,
                        prompt_b=prompt_a,
                        
                    )
            m_ab = run_prompt_separation_test(
                        base_model=base_model,
                        train_dataset=train_dataset,
                        cfg=cfg,
                        device=device,
                        n_samples=n_samples,
                        white_bg=white_bg,
                        ndc_ray=ndc_ray,
                        param_mode=mode,
                        num_steps=500,
                        seed=seed,
                        run_name=f"{mode}_s{seed}_AB",
                        prompt_a=prompt_a,
                        prompt_b=prompt_b,
                    )
            results[(mode, "A_vs_B")].append(m_ab)
            results[(mode, "A_vs_A")].append(m_aa)
        
        # Summary for this mode
        print(f"\n===== SUMMARY MODE: {mode} =====")
        for test_name in ["A_vs_B", "A_vs_A"]:
            vals = results[(mode, test_name)]
            dAe_mu, dAe_sd = mean_std([v["drift_A_eval"] for v in vals])
            dBe_mu, dBe_sd = mean_std([v["drift_B_eval"] for v in vals])
            fde_mu, fde_sd = mean_std([v["final_diff_eval"] for v in vals])
            spe_mu, spe_sd = mean_std([v["sep_eval"] for v in vals])

            print(f"  drift_A_eval: {dAe_mu:.6f} ± {dAe_sd:.6f}")
            print(f"  drift_B_eval: {dBe_mu:.6f} ± {dBe_sd:.6f}")
            print(f"  final_diff_eval: {fde_mu:.6f} ± {fde_sd:.6f}")
            print(f"  sep_eval: {spe_mu:.3f} ± {spe_sd:.3f}")

            print("================================\n")
            
    run_ablation_suite(model, train_dataset, cfg, device, n_samples, white_bg, ndc_ray)        

if __name__ == "__main__":
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    main()
    
#     python sds_normal_sanity.py \
#   config="config/nv3d_style.yaml" \
#   systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/nv3d_ckpt/nv3d/cook_spinach/nv3d.th" \
#   data.datadir="./data/cook_spinach" \
#   model.model_name="HexPlane_Slim"