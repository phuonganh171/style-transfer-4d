# import kornia
import torch
from torchvision import models, transforms
import torch.nn.functional as F
from icecream import ic
import ot

from transformers import AutoImageProcessor, AutoModel
import torch.nn as nn
import numpy as np
import random

###### estimate linear color transform
def match_colors_for_image_set(content_images, style_img):
    # content_images and style_img have the shape [#pixels, 3]
    # view(-1,3) is like reshape(-1,3) but only works if the tensor is contigous (elements are stored in a single, continuous block of memory without any gaps)
    content_sub = content_images.view(-1, 3)
    style_sub = style_img.view(-1, 3).to(content_sub.device)

    mu_c = content_sub.mean(0, keepdim=True)
    mu_s = style_sub.mean(0, keepdim=True)

    cov_c = torch.matmul((content_sub - mu_c).transpose(1, 0), content_sub - mu_c) / float(content_sub.size(0))
    cov_s = torch.matmul((style_sub - mu_s).transpose(1, 0), style_sub - mu_s) / float(style_sub.size(0))

    # eigenvectors and eigenvalues
    u_c, sig_c, _ = torch.svd(cov_c)
    u_s, sig_s, _ = torch.svd(cov_s)

    u_c_i = u_c.transpose(1, 0)
    u_s_i = u_s.transpose(1, 0)

    scl_c = torch.diag(1.0 / torch.sqrt(torch.clamp(sig_c, 1e-8, 1e8)))
    scl_s = torch.diag(torch.sqrt(torch.clamp(sig_s, 1e-8, 1e8)))

    tmp_mat = u_s @ scl_s @ u_s_i @ u_c @ scl_c @ u_c_i
    tmp_vec = mu_s.view(1, 3) - mu_c.view(1, 3) @ tmp_mat.T

    content_sub = content_sub @ tmp_mat.T + tmp_vec.view(1, 3)
    content_sub = content_sub.contiguous().clamp_(0.0, 1.0)

    tf = torch.eye(4).float().to(tmp_mat.device)
    tf[:3, :3] = tmp_mat
    tf[:3, 3:4] = tmp_vec.T
    return content_sub, tf


class VGG(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vgg = models.vgg16(pretrained=True).eval()
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def get_feats(self, x, layers=[], supress_assert=True):
        # Layer indexes:
        # Conv1_*: 1,3
        # Conv2_*: 6,8
        # Conv3_*: 11, 13, 15
        # Conv4_*: 18, 20, 22
        # Conv5_*: 25, 27, 29
        print(f"[DEBUG] BEFORE NORMALIZE VGG x min: {x.min().item()}, x max: {x.max().item()}")
        
        if not supress_assert:
            assert x.min() >= 0.0 and x.max() <= 1.0, "input is expected to be an image scaled between 0 and 1"
            
        # Check if input x is a depth map (1, 1, h,w)
        if len(x.shape) == 4 and x.shape[1] == 1:
            # Replicate the depth map along the channel dimension to make it [1, 3, h, w]
            x = x.repeat(1, 3, 1, 1)
            
        # If the input has the shape [1, 3, h, w] already, no need to replicate
        assert x.shape[1] == 3, "The input must have 3 channels after replication"  
        
        print(x.shape)
        
        x = self.normalize(x)
        final_ix = max(layers)
        outputs = []
        print(f"[DEBUG] AFTER NORMALIZE VGG x min: {x.min().item()}, x max: {x.max().item()}")

        for ix, layer in enumerate(self.vgg.features):
            x = layer(x)
            if ix in layers:
                outputs.append(x)

            if ix == final_ix:
                break

        return outputs
    

class DINOv2(nn.Module):
    def __init__(self, model_name="facebook/dinov2-base", input_size=224):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.input_size = input_size

    @torch.no_grad()
    def get_feats(self, x):
        """
        x: torch.Tensor of shape [B, 3, H, W]
        Returns: torch.Tensor of shape [B, C, H_feat, W_feat]
        """
        
        # Clamp and normalize input to [0, 1]
        x = x.clamp(0, 1)

        # Resize to square input size expected by DINOv2
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
        
        # Preprocessing (resize + normalization expected by DINOv2)
        inputs = self.processor(images=x, return_tensors="pt")
        inputs = {k: v.to(x.device) for k, v in inputs.items()}

        # Get token embeddings
        outputs = self.model(**inputs)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]  # remove CLS token

        B, N, C = patch_tokens.shape
        H_feat = W_feat = int(N ** 0.5)  # assumes square input image

        # Reshape to [B, C, H_feat, W_feat]
        feats = patch_tokens.permute(0, 2, 1).contiguous().view(B, C, H_feat, W_feat)
        return feats
   
    
def extract_patches(x, patch_size=5, stride=1):
    """
        x: (b, c, h, w)
        returns: (b, c * patch_size * patch_size, num_patches)
        """
    b, c, h, w = x.size()
    x_patches = F.unfold(x, kernel_size=patch_size, stride=stride, padding=patch_size // 2)
    return x_patches  # shape: [b, c * patch_size * patch_size, num_patches]
    

def cos_distance_patches(a, b, center=True):
    """
    a: [B, D, N]    - Patch features from image A
    b: [B, D, M]    - Patch features from image B
    D = C * k * k
    N = number of patches in A
    M = number of patches in B
    Returns:
        d_mat: [B, N, M] - Cosine distance between all patches in A vs B
    """
    if center:
        a = a - a.mean(dim=2, keepdim=True)
        b = b - b.mean(dim=2, keepdim=True)

    a_norm = torch.norm(a, dim=1, keepdim=True) + 1e-8  # [B, 1, N]
    b_norm = torch.norm(b, dim=1, keepdim=True) + 1e-8  # [B, 1, M]

    a_normalized = a / a_norm
    b_normalized = b / b_norm

    # Cosine similarity: [B, N, M] = [B, N, D] @ [B, D, M]
    sim = torch.bmm(a_normalized.transpose(1, 2), b_normalized)
    dist = 1.0 - sim  # cosine distance

    return dist



def cos_distance(a, b, center=True):
    """a: [b, c, hw]
    b: [b, c, h2w2],
    d_mat: [b, hw, h2w2] - cosine distance between each spatial location of a and b
    """
    # """cosine distance
    if center:
        a = a - a.mean(2, keepdims=True)
        b = b - b.mean(2, keepdims=True)

    a_norm = ((a * a).sum(1, keepdims=True) + 1e-8).sqrt()
    b_norm = ((b * b).sum(1, keepdims=True) + 1e-8).sqrt()

    a = a / (a_norm + 1e-8)
    b = b / (b_norm + 1e-8)

    d_mat = 1.0 - torch.matmul(a.transpose(2, 1), b)
    #print(f"cos distance: d_mat has shape: {d_mat.shape}")
    # """"

    """
    a_norm_sq = (a * a).sum(1).unsqueeze(2)
    b_norm_sq = (b * b).sum(1).unsqueeze(1)

    d_mat = a_norm_sq + b_norm_sq - 2.0 * torch.matmul(a.transpose(2, 1), b)
    """
    return d_mat


def cos_loss(a, b):
    #print(f"cos loss: shape of a is {a.shape}, shape of b is {b.shape} ")
    # """cosine loss
    a_norm = (a * a).sum(1, keepdims=True).sqrt()
    b_norm = (b * b).sum(1, keepdims=True).sqrt()
    a_tmp = a / (a_norm + 1e-8)
    b_tmp = b / (b_norm + 1e-8)
    cossim = (a_tmp * b_tmp).sum(1)
    cos_d = 1.0 - cossim
    #print(f"cos loss shape of cos_d is: {cos_d.shape}")
    #print(f"cos loss shape of cos_d.mean() is: {cos_d.mean().shape}")
    return cos_d.mean()
    # """

    # return ((a - b) ** 2).mean()

# find the nearest neighbour of a in b
def feat_replace(a, b):
    n, c, h, w = a.size()
    n2, c, h2, w2 = b.size()

    assert (n == 1) and (n2 == 1)

    a_flat = a.view(n, c, -1)
    b_flat = b.view(n2, c, -1)
    b_ref = b_flat.clone()

    z_new = []

    # Loop is slow but distance matrix requires a lot of memory
    for i in range(n):
        z_dist = cos_distance(a_flat[i : i + 1], b_flat[i : i + 1])
        #shape : [1, hw, h2w2]

        z_best = torch.argmin(z_dist, 2)
        #[1,hw]
        del z_dist

        z_best = z_best.unsqueeze(1).repeat(1, c, 1)
        feat = torch.gather(b_ref, 2, z_best)

        z_new.append(feat)

    z_new = torch.cat(z_new, 0)
    z_new = z_new.view(n, c, h, w)
    return z_new


def feat_replace_1_1(a, b):
    n, c, h, w = a.size()
    n2, c2, h2, w2 = b.size()

    assert (n == 1) and (n2 == 1)

    a_flat = a.view(n, c, -1)  # [1, C, HW]
    b_flat = b.view(n2, c, -1) # [1, C, H2W2]

    # Match up to the minimum number of vectors
    min_len = min(a_flat.shape[2], b_flat.shape[2])

    # Replace the first `min_len` vectors in a with those from b
    a_flat[:, :, :min_len] = b_flat[:, :, :min_len]

    # Reshape back to original shape
    z_new = a_flat.view(n, c, h, w)
    return z_new


def feat_replace_delete(a, b):
    n, c, h, w = a.size()
    n2, _, h2, w2 = b.size()
    assert n == 1 and n2 == 1

    a_flat = a.view(1, c, -1)          # [1, C, HW]
    b_flat = b.view(1, c, -1)          # [1, C, H2W2]
    b_ref = b_flat.clone()

    z_new = []

    # Compute cosine distances once
    z_dist = cos_distance(a_flat, b_flat)  # [1, HW, H2W2]
    dist = z_dist[0]                       # [HW, H2W2]

    hw, h2w2 = dist.size()

    # Flatten matching using greedy argmin
    matched = torch.full((hw,), -1, dtype=torch.long, device=a.device)
    used = torch.zeros(h2w2, dtype=torch.bool, device=a.device)

    for i in range(hw):
        dist_row = dist[i].clone()
        dist_row[used] = float('inf')
        best_idx = torch.argmin(dist_row).item()

        matched[i] = best_idx
        used[best_idx] = True

        if used.all():  # Early stop if all b used
            break

    # Fill unmatched with original `a` indices
    used_mask = matched != -1
    unused_mask = ~used_mask

    feat = a_flat[0].clone()  # [C, HW]
    if used_mask.any():
        gather_idx = matched[used_mask].unsqueeze(0).repeat(c, 1)  # [C, #used]
        feat[:, used_mask] = torch.gather(b_ref[0], 1, gather_idx)

    out = feat.view(1, c, h, w)
    return out


def feat_replace_one_fit(a, b):
    """
    Replace every feature vector in a with a single randomly selected vector from b.
    Input shapes:
        a: [1, C, H, W]
        b: [1, C, H2, W2]
    """
    n, c, h, w = a.size()
    n2, c2, h2, w2 = b.size()
    
    assert n == 1 and n2 == 1 and c == c2

    # Flatten b: [1, C, H2*W2]
    b_flat = b.view(n2, c, -1)

    # Randomly choose one index from b's spatial dimensions
    total_positions = h2 * w2
    random_index = random.randint(0, total_positions - 1)

    # Get the randomly selected feature vector: shape [C]
    selected_feat = b_flat[0, :, random_index]  # [C]

    # Repeat this feature to match the shape of a: [1, C, H, W]
    selected_feat = selected_feat.view(1, c, 1, 1)
    replaced = selected_feat.expand(n, c, h, w)

    return replaced


def feat_replace_patch(a, b, patch_size=5, stride=1):
    """
    a, b: [1, C, H, W]
    Replaces each patch in a with nearest patch in b using cosine distance.
    """
    n, c, h, w = a.size()
    n2, c2, h2, w2 = b.size()
    assert n == 1 and n2 == 1, "Batch size must be 1 for this implementation."
    assert c == c2, "Channel dimension must match."

    # Extract patches from both feature maps
    a_patches = extract_patches(a, patch_size=patch_size, stride=stride)  # [1, C*k*k, N]
    b_patches = extract_patches(b, patch_size=patch_size, stride=stride)  # [1, C*k*k, M]

    b_ref = b_patches.clone()

    # Compute cosine distance between patches
    z_dist = cos_distance_patches(a_patches, b_patches)  # [1, N, M]

    # Find nearest neighbour patch indices for each patch in a
    z_best = torch.argmin(z_dist, dim=2)  # [1, N]

    # Gather corresponding patches from b_ref using indices
    z_best_expanded = z_best.unsqueeze(1).repeat(1, c * patch_size * patch_size, 1)  # [1, C*k*k, N]
    replaced_patches = torch.gather(b_ref, 2, z_best_expanded)  # [1, C*k*k, N]

    # Fold patches back to image shape
    output = F.fold(
        replaced_patches,
        output_size=(h, w),
        kernel_size=patch_size,
        stride=stride,
        padding=patch_size // 2
    )

    # To compensate overlapping patches summation during fold,
    # we create a ones tensor of the same shape as input and fold it similarly
    ones = torch.ones_like(a)
    divisor = F.fold(
        F.unfold(ones, kernel_size=patch_size, stride=stride),
        output_size=(h, w),
        kernel_size=patch_size,
        stride=stride,
    )

    # Normalize to average overlapping patches
    output = output / divisor.clamp(min=1e-8)

    return output



def guided_feat_replace(a, b, trgt):
    n, c, h, w = a.size()
    n2, c2, h2, w2 = b.size()
    n3, c3, h3, w3 = trgt.size()
    assert (n == 1) and (n2 == 1) and (c == c2) and (n3 == 1) and (h2 == h3) and (w2 == w3)

    a_flat = a.view(n, c, -1)
    b_flat = b.view(n2, c2, -1)
    trgt = trgt.view(n3, c3, -1)

    z_new = []

    # Loop is slow but distance matrix requires a lot of memory
    for i in range(n):
        z_dist = cos_distance(a_flat[i : i + 1], b_flat[i : i + 1])

        z_best = torch.argmin(z_dist, 2)
        del z_dist

        z_best = z_best.unsqueeze(1).repeat(1, c3, 1)
        feat = torch.gather(trgt, 2, z_best)

        z_new.append(feat)

    z_new = torch.cat(z_new, 0)
    z_new = z_new.view(n, c3, h, w)
    return z_new


def nn_loss(outputs, styles, vgg, blocks=[2]):

    blocks.sort()
    block_indexes = [[1, 3], [6, 8], [11, 13, 15], [18, 20, 22], [25, 27, 29]]
    total_loss = 0.0

    all_layers = []
    for block in blocks:
        all_layers += block_indexes[block]

    x_feats_all = vgg.get_feats(outputs, all_layers)
    with torch.no_grad():
        s_feats_all = vgg.get_feats(styles, all_layers)

    ix_map = {}
    for a, b in enumerate(all_layers):
        ix_map[b] = a

    for block in blocks:
        layers = block_indexes[block]
        x_feats = torch.cat([x_feats_all[ix_map[ix]] for ix in layers], 1)
        s_feats = torch.cat([s_feats_all[ix_map[ix]] for ix in layers], 1)

        #bidirectional nnfm
        target_feats_xs = feat_replace(x_feats, s_feats)
        total_loss += cos_loss(x_feats, target_feats_xs)
        target_feats_sx = feat_replace(s_feats, x_feats)
        total_loss += cos_loss(s_feats, target_feats_sx)

    return total_loss


def gram_matrix(feature_maps, center=False):
    """
    feature_maps: b, c, h, w
    gram_matrix: b, c, c
    """
    b, c, h, w = feature_maps.size()
    features = feature_maps.view(b, c, h * w)
    if center:
        features = features - features.mean(dim=-1, keepdims=True)
    G = torch.bmm(features, torch.transpose(features, 1, 2))
    return G

def wasserstein_dist(a,b):
    """compare the feature distributions at each pixel location.
    Therefore, treat each pixel as a point in a n_channels-dimensional feature space
    a and b are feature maps that have shape [1, n_channels, width, height]
    ot.dist expects inputs of shape [n_samples, n_features]
    -> flatten a and b to shape [width * height, n_channels]
    """
    n, c, h, w = a.size()
    n2, c2,h2,w2 = b.size()
    assert (n == 1) and (n2 == 1)
    
    a = a.view(c, h * w).t()
    b = b.view(c2, h2 * w2).t()
    num_samples = h*w
    
    M = ot.dist(a,b)
    weights = torch.ones(num_samples).to("cuda") / num_samples
    weights_2 = torch.ones(h2*w2).to("cuda") / (h2*w2)
    loss_emd = ot.emd2(weights, weights_2, M)
    loss_emd = loss_emd * 1e0
    return loss_emd


# def sinkhorn_loss(x, y, epsilon=0.1, n_iters=50):
#     # x, y: tensors of shape (n,)
#     n = x.shape[0]
#     C = torch.cdist(x.unsqueeze(1), y.unsqueeze(1), p=2).pow(2)

#     mu = torch.ones(n, device=x.device) / n
#     nu = torch.ones(n, device=x.device) / n

#     K = torch.exp(-C / epsilon)

#     u = torch.ones_like(mu)
#     v = torch.ones_like(nu)

#     for _ in range(n_iters):
#         u = mu / (K @ v)
#         v = nu / (K.T @ u)

#     transport_plan = torch.diag(u) @ K @ torch.diag(v)
#     loss = torch.sum(transport_plan * C)

#     return loss

def sinkhorn_loss(features1, features2, epsilon=0.1, n_iters=50):
    """
    Compute differentiable Sinkhorn loss between two feature maps.
    Args:
        features1, features2: Tensors of shape (1, C, H, W)
    Returns:
        Scalar Sinkhorn loss (differentiable)
    """
    assert features1.shape[0] == 1 and features2.shape[0] == 1, "Only batch size 1 supported"

    # Flatten to (N, C)
    f1 = features1.view(features1.shape[1], -1).T  # (H1*W1, C)
    f2 = features2.view(features2.shape[1], -1).T  # (H2*W2, C)

    # Normalize rows to sum to 1 (soft histograms)
    f1 = torch.nn.functional.normalize(f1, p=1, dim=1)
    f2 = torch.nn.functional.normalize(f2, p=1, dim=1)

    # Cost matrix
    C = torch.cdist(f1, f2, p=2).pow(2)  # (n1, n2)

    n1, n2 = f1.shape[0], f2.shape[0]
    mu = torch.ones(n1, device=f1.device) / n1
    nu = torch.ones(n2, device=f2.device) / n2

    K = torch.exp(-C / epsilon)  # (n1, n2)

    u = torch.ones_like(mu)
    v = torch.ones_like(nu)

    for _ in range(n_iters):
        u = mu / (K @ v + 1e-8)     # (n1,)
        v = nu / (K.T @ u + 1e-8)   # (n2,)

    transport = torch.diag(u) @ K @ torch.diag(v)
    loss = torch.sum(transport * C)

    return loss

class NNLoss(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.vgg = VGG().to(device)
        self.dinov2 = DINOv2().to(device)

    def forward(
        self,
        outputs,
        styles,
        outputs_depth,
        styles_depth,
        blocks=[
            2,
        ],
        loss_names=["nn_loss"],  # can also include 'gram_loss', 'content_loss'
        contents=None
    ):
        blocks.sort()
        block_indexes = [[1, 3], [6, 8], [11, 13, 15], [18, 20, 22], [25, 27, 29]]

        all_layers = []
        for block in blocks:
            all_layers += block_indexes[block]
        
        print("\nGet vgg feats x_feats_all")
        x_feats_all = self.vgg.get_feats(outputs, all_layers)
        if outputs_depth is not None:
           print("\nGet vgg feats x_depth_feats_all")
           x_depth_feats_all = self.vgg.get_feats(outputs_depth, all_layers)
        with torch.no_grad():
            print("\nGet vgg feats s_feats_all")
            s_feats_all = self.vgg.get_feats(styles, all_layers)
            if styles_depth is not None:
               print("\nGet vgg feats s_depth_feats_all")
               s_depth_feats_all = self.vgg.get_feats(styles_depth, all_layers)
            if "content_loss" in loss_names:
                print("\nGet vgg feats content_feats_all")
                content_feats_all = self.vgg.get_feats(contents, all_layers)

        ix_map = {}
        for a, b in enumerate(all_layers):
            ix_map[b] = a

        nn_loss = 0.0
        gram_loss = 0.0
        content_loss = 0.0
        ws_loss = 0.0
        nn_with_depth_loss = 0.0
        nn_only_depth_loss = 0.0
        gram_loss_depth = 0.0
        sinkkorn_loss_depth = 0.0
        sinkkorn_loss_all = 0.0
        for block in blocks:
            layers = block_indexes[block]
            x_feats = torch.cat([x_feats_all[ix_map[ix]] for ix in layers], 1)
            #ic(x_feats.shape) #[1, 256, 189, 252]
            s_feats = torch.cat([s_feats_all[ix_map[ix]] for ix in layers], 1)
            if outputs_depth is not None and styles_depth is not None:
               x_depth_feats = torch.cat([x_depth_feats_all[ix_map[ix]] for ix in layers], 1)
               #ic(x_depth_feats.shape) #[1, 256, 189, 252]
               s_depth_feats = torch.cat([s_depth_feats_all[ix_map[ix]] for ix in layers], 1)
            
            if "nn_with_depth_loss" in loss_names:
                target_h, target_w = x_feats.shape[2], x_feats.shape[3]
                x_depth_feats = F.interpolate(x_depth_feats, size=(target_h, target_w), mode='bilinear', align_corners=False)
                
                target_depth_h, target_depth_w = s_feats.shape[2], s_feats.shape[3]
                s_depth_feats = F.interpolate(s_depth_feats, size=(target_depth_h, target_depth_w), mode='bilinear', align_corners=False)
                
                #concatenate rgb feature map and depth feature map along the channel dimension
                x_with_depth_feats = torch.cat((x_feats, x_depth_feats), 1)
                s_with_depth_feats = torch.cat((s_feats, s_depth_feats), 1)
                target_feats = feat_replace_patch(x_with_depth_feats, s_with_depth_feats)
                rgb_target_feats, depth_target_feats = torch.split(target_feats, int(target_feats.shape[1]/2), dim=1)
                #loss
                depth_weight = 50
                nn_with_depth_loss += cos_loss(x_feats, rgb_target_feats)
                nn_with_depth_loss += depth_weight * cos_loss(x_depth_feats, depth_target_feats)
                
                #bi
                """ target_feats_2 = feat_replace(s_with_depth_feats, x_with_depth_feats)
                rgb_target_feats_2, depth_target_feats_2 = torch.split(target_feats_2, int(target_feats.shape[1]/2), dim=1)
                nn_with_depth_loss += cos_loss(s_feats, rgb_target_feats_2)
                nn_with_depth_loss += cos_loss(s_depth_feats, depth_target_feats_2) """
                
                
            if "nn_with_depth_loss_1_1" in loss_names:
                target_h, target_w = x_feats.shape[2], x_feats.shape[3]
                x_depth_feats = F.interpolate(x_depth_feats, size=(target_h, target_w), mode='bilinear', align_corners=False)
                
                target_depth_h, target_depth_w = s_feats.shape[2], s_feats.shape[3]
                s_depth_feats = F.interpolate(s_depth_feats, size=(target_depth_h, target_depth_w), mode='bilinear', align_corners=False)
                
                #concatenate rgb feature map and depth feature map along the channel dimension
                x_with_depth_feats = torch.cat((x_feats, x_depth_feats), 1)
                s_with_depth_feats = torch.cat((s_feats, s_depth_feats), 1)
                target_feats = feat_replace_1_1(x_with_depth_feats, s_with_depth_feats)
                rgb_target_feats, depth_target_feats = torch.split(target_feats, int(target_feats.shape[1]/2), dim=1)
                #loss
                depth_weight = 50
                nn_with_depth_loss += cos_loss(x_feats, rgb_target_feats)
                nn_with_depth_loss += depth_weight * cos_loss(x_depth_feats, depth_target_feats)
                
            if "nn_with_depth_loss_delete" in loss_names:
                target_h, target_w = x_feats.shape[2], x_feats.shape[3]
                x_depth_feats = F.interpolate(x_depth_feats, size=(target_h, target_w), mode='bilinear', align_corners=False)
                
                target_depth_h, target_depth_w = s_feats.shape[2], s_feats.shape[3]
                s_depth_feats = F.interpolate(s_depth_feats, size=(target_depth_h, target_depth_w), mode='bilinear', align_corners=False)
                
                #concatenate rgb feature map and depth feature map along the channel dimension
                x_with_depth_feats = torch.cat((x_feats, x_depth_feats), 1)
                s_with_depth_feats = torch.cat((s_feats, s_depth_feats), 1)
                target_feats = feat_replace_delete(x_with_depth_feats, s_with_depth_feats)
                rgb_target_feats, depth_target_feats = torch.split(target_feats, int(target_feats.shape[1]/2), dim=1)
                #loss
                depth_weight = 50
                nn_with_depth_loss += cos_loss(x_feats, rgb_target_feats)
                nn_with_depth_loss += depth_weight * cos_loss(x_depth_feats, depth_target_feats)
                
            if "nn_with_depth_loss_one_fit" in loss_names:
                target_h, target_w = x_feats.shape[2], x_feats.shape[3]
                x_depth_feats = F.interpolate(x_depth_feats, size=(target_h, target_w), mode='bilinear', align_corners=False)
                
                target_depth_h, target_depth_w = s_feats.shape[2], s_feats.shape[3]
                s_depth_feats = F.interpolate(s_depth_feats, size=(target_depth_h, target_depth_w), mode='bilinear', align_corners=False)
                
                #concatenate rgb feature map and depth feature map along the channel dimension
                x_with_depth_feats = torch.cat((x_feats, x_depth_feats), 1)
                s_with_depth_feats = torch.cat((s_feats, s_depth_feats), 1)
                target_feats = feat_replace_one_fit(x_with_depth_feats, s_with_depth_feats)
                rgb_target_feats, depth_target_feats = torch.split(target_feats, int(target_feats.shape[1]/2), dim=1)
                #loss
                depth_weight = 50
                nn_with_depth_loss += cos_loss(x_feats, rgb_target_feats)
                nn_with_depth_loss += depth_weight * cos_loss(x_depth_feats, depth_target_feats)            
                
            if "nn_only_depth_loss" in loss_names:
                 target_depth_feats = feat_replace_patch(x_depth_feats, s_depth_feats)
                 nn_only_depth_loss += cos_loss(x_depth_feats, target_depth_feats)
                 
            if "nn_only_depth_loss_1_1" in loss_names:
                 target_depth_feats = feat_replace_1_1(x_depth_feats, s_depth_feats)
                 nn_only_depth_loss += cos_loss(x_depth_feats, target_depth_feats)
                 
            if "nn_only_depth_loss_delete" in loss_names:
                 target_depth_feats = feat_replace_delete(x_depth_feats, s_depth_feats)
                 nn_only_depth_loss += cos_loss(x_depth_feats, target_depth_feats)
                 
            if "nn_only_depth_loss_one_fit" in loss_names:
                 target_depth_feats = feat_replace_one_fit(x_depth_feats, s_depth_feats)
                 nn_only_depth_loss += cos_loss(x_depth_feats, target_depth_feats)                  

            if "nn_loss" in loss_names:
                # bidirectional nnfm loss
                target_feats_xs = feat_replace_patch(x_feats, s_feats)
                nn_loss += cos_loss(x_feats, target_feats_xs)
                target_feats_sx = feat_replace_patch(s_feats, x_feats)
                nn_loss += cos_loss(s_feats, target_feats_sx)
                
            if "nn_loss_1_1" in loss_names:
                # bidirectional nnfm loss
                target_feats_xs = feat_replace_1_1(x_feats, s_feats)
                nn_loss += cos_loss(x_feats, target_feats_xs)
                target_feats_sx = feat_replace_1_1(s_feats, x_feats)
                nn_loss += cos_loss(s_feats, target_feats_sx)
                
            if "nn_loss_one_fit" in loss_names:
                # bidirectional nnfm loss
                target_feats_xs = feat_replace_one_fit(x_feats, s_feats)
                nn_loss += cos_loss(x_feats, target_feats_xs)
                target_feats_sx = feat_replace_one_fit(s_feats, x_feats)
                nn_loss += cos_loss(s_feats, target_feats_sx)
                
            if "nn_loss_delete" in loss_names:
                # bidirectional nnfm loss
                target_feats_xs = feat_replace_delete(x_feats, s_feats)
                nn_loss += cos_loss(x_feats, target_feats_xs)
                target_feats_sx = feat_replace_delete(s_feats, x_feats)
                nn_loss += cos_loss(s_feats, target_feats_sx)            
                
            if "ws_loss" in loss_names:
                ws_loss += wasserstein_dist(x_feats, s_feats)    

            if "gram_loss" in loss_names:
                gram_loss += torch.mean((gram_matrix(x_feats) - gram_matrix(s_feats)) ** 2)
            
            if "gram_loss_depth" in loss_names:
                gram_loss_depth += torch.mean((gram_matrix(x_depth_feats) - gram_matrix(s_depth_feats)) ** 2) 
                
            if "sinkkorn_loss_depth" in loss_names:
                sinkkorn_loss_depth += sinkhorn_loss(x_depth_feats, s_depth_feats ) 
                
            if "sinkkorn_loss_all" in loss_names:
                # target_h, target_w = x_feats.shape[2], x_feats.shape[3]
                # x_depth_feats = F.interpolate(x_depth_feats, size=(target_h, target_w), mode='bilinear', align_corners=False)
                
                # target_depth_h, target_depth_w = s_feats.shape[2], s_feats.shape[3]
                # s_depth_feats = F.interpolate(s_depth_feats, size=(target_depth_h, target_depth_w), mode='bilinear', align_corners=False)
                
                # #concatenate rgb feature map and depth feature map along the channel dimension
                # x_with_depth_feats = torch.cat((x_feats, x_depth_feats), 1)
                # s_with_depth_feats = torch.cat((s_feats, s_depth_feats), 1)
                # #loss
                # depth_weight = 50
                # sinkkorn_loss_all += sinkhorn_loss(x_with_depth_feats, s_with_depth_feats)
                target_feats_xs = feat_replace_patch(x_feats, s_feats)
                sinkkorn_loss_all += cos_loss(x_feats, target_feats_xs)
                sinkkorn_loss_all += sinkhorn_loss(x_depth_feats, s_depth_feats ) 
                          

            if "content_loss" in loss_names:
                content_feats = torch.cat([content_feats_all[ix_map[ix]] for ix in layers], 1)
                content_loss += torch.mean((content_feats - x_feats) ** 2)

        return nn_loss, ws_loss, gram_loss, content_loss, nn_with_depth_loss, nn_only_depth_loss, gram_loss_depth, sinkkorn_loss_depth, sinkkorn_loss_all

    def get_style_nn(
        self,
        outputs,
        styles,
        blocks=[
            2,
        ],
    ):
        blocks.sort()
        block_indexes = [[1, 3], [6, 8], [11, 13, 15], [18, 20, 22], [25, 27, 29]]

        all_layers = []
        for block in blocks:
            all_layers += block_indexes[block]

        x_feats_all = self.vgg.get_feats(outputs, all_layers)
        with torch.no_grad():
            s_feats_all = self.vgg.get_feats(styles, all_layers)

        ix_map = {}
        for a, b in enumerate(all_layers):
            ix_map[b] = a

        trgt_feats = []
        for block in blocks:
            layers = block_indexes[block]
            x_feats = torch.cat([x_feats_all[ix_map[ix]] for ix in layers], 1)
            s_feats = torch.cat([s_feats_all[ix_map[ix]] for ix in layers], 1)

            _, _, h, w = s_feats.size()
            styles_resample = F.interpolate(styles, (h, w), mode="bilinear")
            # ic(x_feats.shape, s_feats.shape, styles_resample.shape)

            feats = guided_feat_replace(x_feats, s_feats, styles_resample)
            trgt_feats.append(feats)

        return trgt_feats


if __name__ == "__main__":
    vgg = VGG().cuda()
    fake_output = torch.rand(1, 3, 256, 256).cuda()
    fake_style = torch.rand(1, 3, 256, 256).cuda()

    # Blocks are 0-indexed (Conv1 = 0, Conv2 = 1, etc)
    loss = nn_loss(fake_output, fake_style, vgg, blocks=[2])
    print(loss)
