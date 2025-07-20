import torch

from hexplane.model.HexPlane import HexPlane
from hexplane.model.HexPlane_GS import HexPlane_GS
from hexplane.model.HexPlane_Slim import HexPlane_Slim
from hexplane.model.HexPlane_Slim_Deform import HexPlane_Slim_Deform
from hexplane.render.util.util import N_to_reso


def init_model(cfg, aabb, near_far, device):
    reso_cur = N_to_reso(cfg.model.N_voxel_init, aabb, cfg.model.nonsquare_voxel)

    if cfg.systems.ckpt is not None:
        model = torch.load(cfg.systems.ckpt, map_location=device)
    else:
        # There are two types of upsampling: aligned and unaligned.
        # Aligned upsampling: N_t = 2 * N_t-1 - 1. Like: |--|--| ->upsampling -> |-|-|-|-|, where | represents sampling points and - represents distance.
        # Unaligned upsampling: We use linear_interpolation to get the new sampling points without considering the above rule.
        if cfg.model.upsampling_type == "aligned":
            reso_cur = [reso_cur[i] // 2 * 2 + 1 for i in range(len(reso_cur))]
        model = eval(cfg.model.model_name)(
            aabb, reso_cur, device, cfg.model.time_grid_init, near_far, **cfg.model
        )
    return model, reso_cur


# def init_model(cfg, aabb, near_far, device, grid_size_override=None, time_grid_override=None):
#     """
#     Initializes a new model instance.
#     Can accept resolution overrides to match a checkpoint.
#     """
#     if grid_size_override is not None:
#         reso_cur = grid_size_override
#         print(f"Using provided grid size override: {reso_cur}")
#     else:
#         reso_cur = N_to_reso(cfg.model.N_voxel_init, aabb, cfg.model.nonsquare_voxel)
#         print(f"Calculated initial grid size: {reso_cur}")

#     if time_grid_override is not None:
#         time_grid_init = time_grid_override
#         print(f"Using provided time grid override: {time_grid_init}")
#     else:
#         time_grid_init = cfg.model.time_grid_init

#     if cfg.model.upsampling_type == "aligned":
#         reso_cur = [res // 2 * 2 + 1 for res in reso_cur]
    
#     model = eval(cfg.model.model_name)(
#         aabb, reso_cur, device, time_grid_init, near_far, **cfg.model
#     )
    
#     return model, reso_cur
