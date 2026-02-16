# GenGeo: Generative Geometry Stylization for Dynamic Radiance Fields via Score Distillation

## TMLR Submission Execution Plan

---

## Core Idea

**The Insight:** Everyone uses Score Distillation Sampling (SDS) on RGB images. Nobody has applied SDS to geometry/depth space. This is genuinely unexplored.

**The Problem:** Transfer-based geometry stylization (NNFM) requires explicit depth targets. It cannot handle conceptual geometric styles ("make it angular") or generate geometry beyond what's in the style image.

**Our Solution:** Apply SDS to rendered normal maps, using diffusion model priors to GENERATE stylized geometry guided by text prompts.

**Why Dynamic Matters:** Image SDS applied per-frame causes temporal flickering in geometry. We introduce deformation-space temporal consistency to maintain coherence during generation.

---

## Technical Novelty

| Aspect | Prior Work | Ours |
|--------|------------|------|
| SDS target | RGB images | Normal maps (geometry) |
| Geometry stylization | NNFM matching (transfer) | SDS guidance (generation) |
| Input for geometry | Style depth map required | Text prompt only |
| Temporal consistency | Match same target | Deformation-space regularization |

**First Paper To:**
1. Apply SDS to geometry/depth space for 3D scenes
2. Enable text-guided geometry stylization
3. Address temporal consistency for generative (not transfer) geometry

---

## Method Overview

```
Input:
  - Multi-view video (NV3D: 21 cameras, synchronized)
  - Text prompt for geometry: "angular fragmented cubist surfaces"
  - (Optional) Style image for appearance

Pipeline:
  1. Pre-train photorealistic HexPlane [existing]
  2. Initialize deformation field D(x, t)
  3. For each iteration:
     a. Sample random camera c and time t
     b. Render depth → convert to normal map
     c. Compute Geometry SDS loss with text prompt
     d. Compute temporal consistency loss on deformation field
     e. Backprop to update deformation field
  4. (Optional) Stylize appearance with NNFM

Output:
  - Dynamic radiance field with generated geometric style
```

---

## Technical Architecture

### 1. Geometry Score Distillation Sampling (Geo-SDS)

The core contribution. We apply SDS to normal map renders instead of RGB.

```python
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, DDIMScheduler

class GeometrySDS:
    """
    Score Distillation Sampling for geometry via normal maps.
    
    Key insight: Diffusion models understand surface structure from normal maps
    because they resemble natural images (color-coded surface orientations).
    """
    
    def __init__(self, device="cuda", model_id="stabilityai/stable-diffusion-2-1"):
        # Load Stable Diffusion
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16
        ).to(device)
        
        self.vae = self.pipe.vae
        self.unet = self.pipe.unet
        self.text_encoder = self.pipe.text_encoder
        self.tokenizer = self.pipe.tokenizer
        self.scheduler = DDIMScheduler.from_pretrained(
            model_id, subfolder="scheduler"
        )
        
        self.device = device
        
        # SDS parameters
        self.min_step = 20    # Avoid very noisy timesteps
        self.max_step = 980   # Avoid near-clean timesteps
        self.guidance_scale = 100  # CFG scale for SDS
        
    def depth_to_normal(self, depth):
        """
        Convert depth map to RGB normal map.
        
        Normal maps look like natural images to diffusion models:
        - Blue-ish = surfaces facing camera
        - Red/green tints = angled surfaces
        
        Args:
            depth: [B, H, W] rendered depth
            
        Returns:
            normal_rgb: [B, 3, H, W] RGB normal map in [0, 1]
        """
        # Compute spatial gradients
        dz_dx = torch.zeros_like(depth)
        dz_dy = torch.zeros_like(depth)
        
        dz_dx[:, :, :-1] = depth[:, :, 1:] - depth[:, :, :-1]
        dz_dy[:, :-1, :] = depth[:, 1:, :] - depth[:, :-1, :]
        
        # Construct normal vectors: n = (-dz/dx, -dz/dy, 1)
        normal = torch.stack([-dz_dx, -dz_dy, torch.ones_like(depth)], dim=1)
        
        # Normalize
        normal = F.normalize(normal, dim=1)
        
        # Convert to RGB [0, 1]: (n + 1) / 2
        normal_rgb = (normal + 1) / 2
        
        return normal_rgb
    
    def encode_text(self, prompt):
        """Encode text prompt for conditioning."""
        tokens = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids.to(self.device)
        
        with torch.no_grad():
            text_embeddings = self.text_encoder(tokens)[0]
        
        # Unconditional embedding for CFG
        uncond_tokens = self.tokenizer(
            "",
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt"
        ).input_ids.to(self.device)
        
        with torch.no_grad():
            uncond_embeddings = self.text_encoder(uncond_tokens)[0]
        
        # Concat for classifier-free guidance
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])
        
        return text_embeddings
    
    def encode_image(self, image):
        """Encode image to latent space."""
        # image: [B, 3, H, W] in [0, 1]
        image = 2 * image - 1  # Scale to [-1, 1]
        
        # Resize to 512x512 for SD
        image = F.interpolate(image, size=(512, 512), mode='bilinear')
        
        # Encode
        latent = self.vae.encode(image.half()).latent_dist.sample()
        latent = latent * 0.18215  # Scaling factor
        
        return latent
    
    def decode_latent(self, latent):
        """Decode latent to image (for visualization)."""
        latent = latent / 0.18215
        image = self.vae.decode(latent).sample
        image = (image + 1) / 2
        return image
    
    def sds_loss(self, rendered_depth, text_prompt, 
                 geometry_prompt_template="3D surface geometry with {style}, normal map rendering"):
        """
        Compute SDS loss for geometry stylization.
        
        Args:
            rendered_depth: [B, H, W] depth from deformed radiance field
            text_prompt: str, e.g., "angular cubist fragmented"
            
        Returns:
            loss: scalar SDS loss
            grad: gradient for visualization/debugging
        """
        # Convert depth to normal map
        normal_rgb = self.depth_to_normal(rendered_depth)  # [B, 3, H, W]
        
        # Full prompt
        full_prompt = geometry_prompt_template.format(style=text_prompt)
        
        # Encode text
        text_embeddings = self.encode_text(full_prompt)
        
        # Encode normal map to latent
        latent = self.encode_image(normal_rgb)  # [B, 4, 64, 64]
        
        # Sample random timestep
        t = torch.randint(
            self.min_step, self.max_step, (latent.shape[0],),
            device=self.device
        ).long()
        
        # Add noise
        noise = torch.randn_like(latent)
        noisy_latent = self.scheduler.add_noise(latent, noise, t)
        
        # Predict noise with CFG
        latent_model_input = torch.cat([noisy_latent] * 2)
        t_input = torch.cat([t] * 2)
        
        with torch.no_grad():
            noise_pred = self.unet(
                latent_model_input,
                t_input,
                encoder_hidden_states=text_embeddings
            ).sample
        
        # CFG
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + self.guidance_scale * (
            noise_pred_text - noise_pred_uncond
        )
        
        # SDS gradient
        # w(t) weighting - higher weight for lower noise levels
        w = (1 - self.scheduler.alphas_cumprod[t]).view(-1, 1, 1, 1)
        
        grad = w * (noise_pred - noise)
        
        # Compute loss (gradient is what matters, loss is for logging)
        loss = F.mse_loss(latent, (latent - grad).detach(), reduction='mean')
        
        # The key: backprop grad through latent → normal → depth → deformation
        # This is done by retaining the computation graph
        latent.backward(gradient=grad, retain_graph=True)
        
        return loss, grad
    
    def sds_loss_with_grad(self, rendered_depth, text_prompt):
        """
        Alternative: Return gradient directly for manual backward.
        Use this if automatic backward causes memory issues.
        """
        normal_rgb = self.depth_to_normal(rendered_depth)
        
        # ... same as above until grad computation ...
        
        # Return grad w.r.t. normal_rgb
        # User must manually backprop through depth_to_normal
        return grad_wrt_normal


### 2. Deformation Field Architecture

```python
class HexPlaneDeformationField(nn.Module):
    """
    Learnable deformation field that modifies geometry.
    Uses same HexPlane structure for consistency with backbone.
    
    Key design choices:
    - Separate deformation planes (not modifying original HexPlane)
    - Bounded deformation magnitude (stability)
    - Smooth deformation prior built-in
    """
    
    def __init__(self, resolution=128, feature_dim=32, 
                 time_resolution=128, max_deform=0.1):
        super().__init__()
        
        self.resolution = resolution
        self.time_resolution = time_resolution
        self.max_deform = max_deform
        
        # Spatial planes: XY, XZ, YZ
        self.plane_xy = nn.Parameter(
            torch.zeros(1, feature_dim, resolution, resolution) * 0.01
        )
        self.plane_xz = nn.Parameter(
            torch.zeros(1, feature_dim, resolution, resolution) * 0.01
        )
        self.plane_yz = nn.Parameter(
            torch.zeros(1, feature_dim, resolution, resolution) * 0.01
        )
        
        # Temporal planes: XT, YT, ZT
        self.plane_xt = nn.Parameter(
            torch.zeros(1, feature_dim, resolution, time_resolution) * 0.01
        )
        self.plane_yt = nn.Parameter(
            torch.zeros(1, feature_dim, resolution, time_resolution) * 0.01
        )
        self.plane_zt = nn.Parameter(
            torch.zeros(1, feature_dim, resolution, time_resolution) * 0.01
        )
        
        # Decoder MLP: features → 3D deformation
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim * 6, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
            nn.Tanh()  # Bounded output
        )
        
    def sample_plane(self, plane, coords):
        """
        Bilinear sampling from feature plane.
        
        Args:
            plane: [1, C, H, W] feature plane
            coords: [N, 2] normalized coordinates in [-1, 1]
            
        Returns:
            features: [N, C]
        """
        # Reshape for grid_sample: [1, 1, N, 2]
        grid = coords.view(1, 1, -1, 2)
        
        # Sample
        features = F.grid_sample(
            plane, grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )  # [1, C, 1, N]
        
        return features.squeeze(0).squeeze(1).T  # [N, C]
    
    def forward(self, x, t):
        """
        Compute deformation at position x and time t.
        
        Args:
            x: [N, 3] positions in [-1, 1]
            t: [N] or scalar, time in [0, 1]
            
        Returns:
            delta: [N, 3] deformation vectors
        """
        if isinstance(t, (int, float)):
            t = torch.full((x.shape[0],), t, device=x.device)
        
        # Sample from each plane
        # Spatial planes
        xy_coords = x[:, :2]  # [N, 2]
        xz_coords = x[:, [0, 2]]
        yz_coords = x[:, 1:]
        
        feat_xy = self.sample_plane(self.plane_xy, xy_coords)
        feat_xz = self.sample_plane(self.plane_xz, xz_coords)
        feat_yz = self.sample_plane(self.plane_yz, yz_coords)
        
        # Temporal planes
        t_norm = t * 2 - 1  # Normalize to [-1, 1]
        xt_coords = torch.stack([x[:, 0], t_norm], dim=-1)
        yt_coords = torch.stack([x[:, 1], t_norm], dim=-1)
        zt_coords = torch.stack([x[:, 2], t_norm], dim=-1)
        
        feat_xt = self.sample_plane(self.plane_xt, xt_coords)
        feat_yt = self.sample_plane(self.plane_yt, yt_coords)
        feat_zt = self.sample_plane(self.plane_zt, zt_coords)
        
        # Concatenate all features
        features = torch.cat([
            feat_xy, feat_xz, feat_yz,
            feat_xt, feat_yt, feat_zt
        ], dim=-1)  # [N, C*6]
        
        # Decode to deformation
        delta = self.decoder(features)  # [N, 3]
        
        # Scale to max deformation
        delta = delta * self.max_deform
        
        return delta
    
    def get_temporal_planes(self):
        """Return temporal planes for regularization."""
        return [self.plane_xt, self.plane_yt, self.plane_zt]
    
    def get_all_planes(self):
        """Return all planes for smoothness regularization."""
        return [
            self.plane_xy, self.plane_xz, self.plane_yz,
            self.plane_xt, self.plane_yt, self.plane_zt
        ]


### 3. Deformation-Space Temporal Consistency

```python
class DeformationTemporalConsistency:
    """
    Key contribution: Temporal consistency for GENERATIVE geometry.
    
    Problem: 
    - Transfer methods (NNFM) maintain consistency by matching same target
    - Generation (SDS) has no explicit target → each frame could differ
    
    Solution:
    - Regularize the deformation field's temporal evolution
    - Preserve temporal structure from original scene
    - If original is smooth, stylized geometry should be smooth too
    """
    
    def __init__(self, pretrained_hexplane):
        """
        Args:
            pretrained_hexplane: Original photorealistic HexPlane
        """
        self.pretrained = pretrained_hexplane
        
        # Analyze temporal dynamics of original scene
        self.original_temporal_stats = self._analyze_temporal_dynamics()
        
    def _analyze_temporal_dynamics(self):
        """
        Compute statistics of how original scene changes over time.
        Used to guide how much deformation can change over time.
        """
        stats = {}
        
        # Get temporal planes from pretrained HexPlane
        temporal_planes = {
            'xt': self.pretrained.grids['xt'],
            'yt': self.pretrained.grids['yt'],
            'zt': self.pretrained.grids['zt']
        }
        
        for name, plane in temporal_planes.items():
            # Compute temporal gradient (change across time dimension)
            temporal_grad = plane[..., 1:] - plane[..., :-1]
            
            stats[name] = {
                'grad_mean': temporal_grad.mean().item(),
                'grad_std': temporal_grad.std().item(),
                'grad_magnitude': temporal_grad.abs().mean().item(),
                'grad_max': temporal_grad.abs().max().item()
            }
        
        return stats
    
    def temporal_consistency_loss(self, deform_field):
        """
        Compute temporal consistency loss on deformation field.
        
        Key idea: Deformation temporal dynamics should not exceed
        original scene's temporal dynamics.
        
        Args:
            deform_field: HexPlaneDeformationField
            
        Returns:
            loss: scalar
        """
        loss = 0.0
        
        temporal_planes = {
            'xt': deform_field.plane_xt,
            'yt': deform_field.plane_yt,
            'zt': deform_field.plane_zt
        }
        
        for name, plane in temporal_planes.items():
            # Compute temporal gradient of deformation
            deform_grad = plane[..., 1:] - plane[..., :-1]
            
            # Get original statistics
            orig_magnitude = self.original_temporal_stats[name]['grad_magnitude']
            
            # Current deformation temporal magnitude
            deform_magnitude = deform_grad.abs().mean()
            
            # Penalize if deformation changes faster than original
            # This allows stylization while preserving motion smoothness
            excess = F.relu(deform_magnitude - orig_magnitude * 2.0)  # Allow 2x
            loss += excess
            
            # Additional smoothness: penalize high-frequency temporal changes
            temporal_smoothness = (deform_grad ** 2).mean()
            loss += 0.1 * temporal_smoothness
        
        return loss
    
    def frame_consistency_loss(self, deform_field, t1, t2, cameras):
        """
        Encourage consistency between adjacent frames.
        
        For nearby times, the rendered geometry should be similar
        (modulo actual scene motion).
        
        Args:
            deform_field: HexPlaneDeformationField
            t1, t2: adjacent timesteps
            cameras: list of camera poses
        """
        loss = 0.0
        
        for cam in cameras[:3]:  # Sample subset of cameras
            # Render depths at both times
            depth1 = render_depth_with_deformation(deform_field, cam, t1)
            depth2 = render_depth_with_deformation(deform_field, cam, t2)
            
            # Compute optical flow between original frames
            # (to know where things moved)
            with torch.no_grad():
                flow = estimate_flow(t1, t2, cam)
            
            # Warp depth1 to depth2 using flow
            depth1_warped = warp_with_flow(depth1, flow)
            
            # Consistency: warped depth should match
            valid_mask = (depth1_warped > 0) & (depth2 > 0)
            if valid_mask.sum() > 0:
                loss += F.l1_loss(depth1_warped[valid_mask], depth2[valid_mask])
        
        return loss


### 4. Spatial Smoothness Regularization

```python
class DeformationSmoothnessLoss:
    """
    Regularize deformation field to be spatially smooth.
    Prevents noisy, discontinuous geometry.
    """
    
    def __init__(self):
        # Sobel filters for gradient computation
        self.sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ]).float().view(1, 1, 3, 3) / 8.0
        
        self.sobel_y = self.sobel_x.transpose(-1, -2)
    
    def tv_loss(self, plane):
        """Total variation loss for a feature plane."""
        dx = plane[..., :, 1:] - plane[..., :, :-1]
        dy = plane[..., 1:, :] - plane[..., :-1, :]
        return (dx.abs().mean() + dy.abs().mean()) / 2
    
    def forward(self, deform_field):
        """
        Compute smoothness loss over all planes.
        """
        loss = 0.0
        
        for plane in deform_field.get_all_planes():
            loss += self.tv_loss(plane)
        
        return loss


### 5. Full Training Pipeline

```python
class GenGeoTrainer:
    """
    Full training pipeline for generative geometry stylization.
    """
    
    def __init__(self, config):
        self.config = config
        self.device = config.device
        
        # Load pretrained photorealistic HexPlane
        print("Loading pretrained HexPlane...")
        self.hexplane = load_hexplane(config.hexplane_path)
        self.hexplane.eval()
        for p in self.hexplane.parameters():
            p.requires_grad = False
        
        # Initialize deformation field
        print("Initializing deformation field...")
        self.deform_field = HexPlaneDeformationField(
            resolution=config.deform_resolution,
            feature_dim=config.feature_dim,
            time_resolution=config.time_resolution,
            max_deform=config.max_deform
        ).to(self.device)
        
        # Initialize losses
        print("Loading Stable Diffusion for SDS...")
        self.geo_sds = GeometrySDS(device=self.device)
        self.temporal_loss = DeformationTemporalConsistency(self.hexplane)
        self.smooth_loss = DeformationSmoothnessLoss()
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.deform_field.parameters(),
            lr=config.lr,
            betas=(0.9, 0.99)
        )
        
        # Loss weights
        self.lambda_sds = config.lambda_sds           # 1.0
        self.lambda_temporal = config.lambda_temporal  # 0.1
        self.lambda_smooth = config.lambda_smooth      # 0.01
        
        # Data
        self.cameras = load_cameras(config.data_path)
        self.num_frames = config.num_frames
        
    def render_depth_with_deformation(self, camera, t):
        """
        Render depth map using deformed geometry.
        
        The deformation field modifies point positions before
        querying the HexPlane.
        """
        # Generate rays
        rays_o, rays_d = get_rays(camera, self.config.img_h, self.config.img_w)
        
        # Sample points along rays
        t_vals = torch.linspace(
            self.config.near, self.config.far, 
            self.config.num_samples, device=self.device
        )
        pts = rays_o[:, None, :] + rays_d[:, None, :] * t_vals[None, :, None]
        # pts: [N_rays, N_samples, 3]
        
        # Apply deformation
        pts_flat = pts.reshape(-1, 3)
        t_time = torch.full((pts_flat.shape[0],), t, device=self.device)
        
        delta = self.deform_field(pts_flat, t_time)
        pts_deformed = pts_flat + delta
        pts_deformed = pts_deformed.reshape(pts.shape)
        
        # Query density from frozen HexPlane
        density = self.hexplane.query_density(pts_deformed, t)
        # density: [N_rays, N_samples]
        
        # Volume rendering for depth
        weights = compute_weights(density, t_vals)  # [N_rays, N_samples]
        depth = (weights * t_vals[None, :]).sum(dim=-1)  # [N_rays]
        
        # Reshape to image
        depth = depth.reshape(self.config.img_h, self.config.img_w)
        
        return depth
    
    def train_step(self, text_prompt):
        """
        Single training step.
        
        Args:
            text_prompt: str, e.g., "angular cubist geometric surfaces"
            
        Returns:
            losses: dict of loss values
        """
        self.optimizer.zero_grad()
        
        # Sample random camera and time
        cam_idx = torch.randint(0, len(self.cameras), (1,)).item()
        camera = self.cameras[cam_idx]
        t = torch.rand(1).item()  # Random time in [0, 1]
        
        # Render depth with deformation
        depth = self.render_depth_with_deformation(camera, t)
        depth = depth.unsqueeze(0)  # Add batch dim
        
        # === SDS Loss ===
        sds_loss, sds_grad = self.geo_sds.sds_loss(depth, text_prompt)
        
        # === Temporal Consistency Loss ===
        temporal_loss = self.temporal_loss.temporal_consistency_loss(
            self.deform_field
        )
        
        # === Smoothness Loss ===
        smooth_loss = self.smooth_loss(self.deform_field)
        
        # === Total Loss ===
        total_loss = (
            self.lambda_sds * sds_loss +
            self.lambda_temporal * temporal_loss +
            self.lambda_smooth * smooth_loss
        )
        
        # Backward
        total_loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(
            self.deform_field.parameters(), 
            max_norm=1.0
        )
        
        # Update
        self.optimizer.step()
        
        return {
            'total': total_loss.item(),
            'sds': sds_loss.item(),
            'temporal': temporal_loss.item(),
            'smooth': smooth_loss.item()
        }
    
    def train(self, text_prompt, num_iterations=1000):
        """
        Full training loop.
        """
        print(f"Training with prompt: '{text_prompt}'")
        print(f"Iterations: {num_iterations}")
        
        losses_history = []
        
        for i in range(num_iterations):
            losses = self.train_step(text_prompt)
            losses_history.append(losses)
            
            if i % 100 == 0:
                print(f"Iter {i}: total={losses['total']:.4f}, "
                      f"sds={losses['sds']:.4f}, "
                      f"temporal={losses['temporal']:.4f}, "
                      f"smooth={losses['smooth']:.4f}")
            
            if i % 500 == 0:
                self.visualize(f"vis/iter_{i:05d}.png", text_prompt)
        
        return losses_history
    
    def visualize(self, save_path, text_prompt):
        """Render and save visualization."""
        with torch.no_grad():
            # Render from multiple views and times
            depths = []
            for t in [0.0, 0.33, 0.66, 1.0]:
                for cam_idx in [0, 10, 20]:  # 3 cameras
                    depth = self.render_depth_with_deformation(
                        self.cameras[cam_idx], t
                    )
                    depths.append(depth)
            
            # Create grid visualization
            save_depth_grid(depths, save_path, title=text_prompt)


---

## Loss Function Summary

```
L_total = λ_sds * L_sds + λ_temporal * L_temporal + λ_smooth * L_smooth

Where:
- L_sds: Score Distillation Sampling on normal maps
  → Guides geometry toward text-described style
  
- L_temporal: Deformation-space temporal consistency  
  → Prevents flickering by regularizing temporal planes
  
- L_smooth: Spatial smoothness (total variation)
  → Prevents noisy, discontinuous deformations

Default weights:
- λ_sds = 1.0
- λ_temporal = 0.1
- λ_smooth = 0.01
```

---

## Prompt Engineering for Geometry

Effective prompts for geometry SDS:

| Desired Effect | Prompt |
|----------------|--------|
| Angular/Cubist | "angular fragmented cubist geometric surfaces, hard edges, planar facets" |
| Smooth/Organic | "smooth flowing organic curved surfaces, soft rounded forms" |
| Blocky/Voxel | "blocky voxel minecraft-style geometry, cubic shapes, pixelated 3D" |
| Low-poly | "low polygon 3D model, triangular facets, geometric mesh" |
| Bumpy/Textured | "bumpy rough textured surface geometry, irregular protrusions" |
| Art Nouveau | "art nouveau flowing curves, organic decorative swirls" |

Template: "{adjectives} {nouns}, normal map rendering, 3D geometry visualization"

---

## Experiments

### Datasets
- **NV3D (Primary):** Real-world multi-view video, 21 cameras, 30fps
  - Scenes: coffee_martini, cook_spinach, cut_roasted_beef, flame_salmon, sear_steak
- **D-NeRF (Secondary):** Synthetic dynamic scenes for controlled experiments

### Baselines

| Method | Type | Geometry | Dynamic |
|--------|------|----------|---------|
| ARF* | Appearance only | ✗ | Extended |
| Ref-NPR* | Appearance only | ✗ | Extended |
| S-DyRF | Appearance only | ✗ | Native |
| Geo-SRF* | Transfer | ✓ | Extended |
| **Ours (GenGeo)** | **Generation** | **✓** | **Native** |

### Metrics

| Metric | What it Measures | Used For |
|--------|------------------|----------|
| LPIPS-RGB | Appearance style match | Appearance comparison |
| LPIPS-Depth | Geometry style match | Transfer methods |
| FID-Normal | Quality of generated normals | Generation quality |
| Temporal Consistency | Flickering (LPIPS between frames) | Temporal coherence |
| Multi-view Consistency | Cross-camera agreement | 3D coherence |
| User Study | Human preference | Overall quality |

### Ablation Studies

| Ablation | Purpose |
|----------|---------|
| w/o SDS (use NNFM) | Show generation vs transfer difference |
| w/o temporal loss | Show importance for dynamic scenes |
| w/o smoothness loss | Show importance for clean geometry |
| Different prompts | Sensitivity to prompt wording |
| Different deform_scale | Trade-off: expressiveness vs stability |
| Static vs dynamic scenes | When does dynamic matter? |

---

## Timeline (10 weeks)

### Week 1: Setup & SDS Integration
- [ ] Set up codebase with pretrained HexPlane
- [ ] Implement depth → normal map conversion
- [ ] Integrate Stable Diffusion for SDS
- [ ] Test basic SDS on single static frame
- [ ] Verify gradients flow correctly

### Week 2: Deformation Field
- [ ] Implement HexPlaneDeformationField
- [ ] Test deformation on static scene first
- [ ] Implement depth rendering with deformation
- [ ] Debug any numerical issues

### Week 3: Temporal Consistency
- [ ] Implement DeformationTemporalConsistency
- [ ] Analyze original scene temporal statistics
- [ ] Test temporal loss on synthetic motion
- [ ] Tune temporal loss weight

### Week 4: Full Pipeline Integration
- [ ] Combine all components
- [ ] Full training on one NV3D scene
- [ ] Debug and stabilize training
- [ ] Generate first results

### Week 5: Prompt Engineering & Tuning
- [ ] Test various geometry prompts
- [ ] Find effective prompt templates
- [ ] Tune hyperparameters (λ values)
- [ ] Document what works/doesn't

### Week 6: Baselines & Comparisons
- [ ] Run ARF*, Ref-NPR*, S-DyRF on all scenes
- [ ] Run Geo-SRF* (your existing NNFM version)
- [ ] Run GenGeo on all scenes
- [ ] Generate comparison visualizations

### Week 7: Quantitative Evaluation
- [ ] Compute all metrics
- [ ] Create comparison tables
- [ ] Analyze results
- [ ] Identify any gaps

### Week 8: Ablations
- [ ] Run all ablation experiments
- [ ] Analyze each component's contribution
- [ ] Create ablation tables/figures
- [ ] Document failure cases

### Week 9: User Study & Polish
- [ ] Design user study
- [ ] Run on Prolific (N=50+)
- [ ] Analyze results
- [ ] Generate final visualizations
- [ ] Create supplementary videos

### Week 10: Paper Writing
- [ ] Write method section
- [ ] Write experiments section
- [ ] Write introduction
- [ ] Create all figures
- [ ] Internal review and polish

---

## Risk Mitigation

### Risk 1: SDS doesn't work on normal maps
**Mitigation:** 
- Test early (Week 1)
- Try different normal map visualizations (RGB normals, grayscale depth, edge-enhanced)
- If fails completely: fall back to fine-tuned ControlNet on normals

### Risk 2: Temporal flickering despite regularization
**Mitigation:**
- Increase λ_temporal
- Add explicit frame-to-frame consistency loss
- Use lower SDS guidance scale (less aggressive changes)

### Risk 3: Deformation too weak or too strong
**Mitigation:**
- Tune max_deform parameter
- Use curriculum: start with small deformation, increase over training
- Add magnitude regularization if too large

### Risk 4: Slow training
**Mitigation:**
- Use fp16 for diffusion model
- Reduce image resolution for SDS (256 instead of 512)
- Sample fewer cameras/times per iteration

---

## Code Structure

```
gengeo/
├── models/
│   ├── hexplane.py           # Pretrained HexPlane loading
│   ├── deformation.py        # HexPlaneDeformationField
│   └── rendering.py          # Depth rendering with deformation
├── losses/
│   ├── geometry_sds.py       # GeometrySDS
│   ├── temporal.py           # DeformationTemporalConsistency
│   └── smoothness.py         # DeformationSmoothnessLoss
├── data/
│   ├── nv3d.py               # NV3D dataloader
│   └── dnerf.py              # D-NeRF dataloader
├── train.py                  # Main training script
├── evaluate.py               # Evaluation and metrics
├── visualize.py              # Visualization utilities
└── configs/
    ├── nv3d.yaml
    └── dnerf.yaml
```

---

## Expected Contribution for TMLR

1. **Technical Contribution:** First application of SDS to geometry space for 3D stylization

2. **Methodological Contribution:** Deformation-space temporal consistency for generative (not transfer) geometry

3. **Empirical Contribution:** Comprehensive comparison of transfer vs generation approaches for dynamic geometry stylization

4. **Practical Contribution:** Text-guided geometry stylization capability that enables new use cases

**Framing for TMLR:**
"We investigate generative geometry stylization for dynamic radiance fields, proposing to replace feature-matching with Score Distillation Sampling on normal maps. Our key finding is that temporal consistency for generation requires fundamentally different treatment than for transfer—we introduce deformation-space regularization that preserves the temporal structure of the original scene while allowing geometric modification. Experiments demonstrate that our approach enables text-guided geometry stylization, a capability not possible with transfer-based methods."
