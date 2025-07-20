import imageio
import torch.optim
import json
import os
from os import path
import shutil
import numpy as np
from omegaconf import OmegaConf
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import cv2
from icecream import ic
from PIL import Image

from hexplane.render.style_trainer_6 import StyleTrainer
from hexplane.model import init_model
from config.config import Config
from hexplane.dataloader import get_test_dataset, get_train_dataset

def prepocess_style(style_img, H, W):
    downscale = 4
    style_h, style_w = style_img.shape[:2]
    #ic(style_h, style_w)
    content_long_side = max([H, W])
    if style_h > style_w:
        style_img = cv2.resize(
            style_img,
            (int(content_long_side / style_h * style_w), content_long_side),
            interpolation=cv2.INTER_AREA,
        )
    else:
        style_img = cv2.resize(
            style_img,
            (content_long_side, int(content_long_side / style_w * style_h)),
            interpolation=cv2.INTER_AREA,
        )

    ic(H, W, style_h, style_w, style_img.shape[0], style_img.shape[1])

    # Downscale by factor (smaller details)
    new_h = style_img.shape[0] // downscale
    new_w = style_img.shape[1] // downscale
    style_img = cv2.resize(style_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Horizontal tiling
    num_tiles = int(np.ceil(W / new_w))
    style_img_tiled = np.tile(style_img, (1, num_tiles, 1))  # tile horizontally

    # Crop to exactly match content width
    style_img_tiled = style_img_tiled[:, :W]

    return style_img_tiled



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float32)

# Load config file from base config, yaml and cli.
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
cfg = OmegaConf.merge(base_cfg, yaml_cfg, cli_cfg)  # merge configs

data_dir = cfg.style.ref_data_dir
with open(os.path.join(data_dir, "data_config.json")) as fp:
    style_dict = json.load(fp)

ic("Optimization step")
cfg.style.color_pre = style_dict["color_pre"]
cfg.style.dataset_type = style_dict["dataset_type"]
cfg.style.scene_name = style_dict["scene_name"]
cfg.style.style_img = style_dict["style_img"]

if cfg.style.style_multiview:
    cfg.style.style_img_multiview = style_dict["style_img_multiview"]
    cfg.style.multiview_img_cam_idx = style_dict["multiview_img_cam_idx"]

# style image
from glob import glob
style_img = imageio.imread(cfg.style.style_img[0]).astype(np.float32) / 255.0
depth_style_img = imageio.imread('./data/style/styleD/pearl_depth.png').astype(np.float32)

cfg.style.style_name = style_dict["style_name"]
#cfg.style.tmpl_idx_test = style_dict["tmpl_idx_test"]
#cfg.style.tmpl_idx_train = style_dict["tmpl_idx_train"]
cfg.style.ref_data_dir = "./dataset/neural_3D/{}".format(
    cfg.style.scene_name) if cfg.style.dataset_type == 'neural3D_NDC' else "./dataset/dnerf/{}".format(
    cfg.style.scene_name)

cfg.style.out_dir = os.path.join(cfg.style.out_dir, cfg.style.dataset_type, cfg.style.scene_name, cfg.style.style_name)
cfg.style.exchange_tmp = True
cfg.style.fast = True

ic(style_dict)
ic(cfg.style.vgg_blocks)

os.makedirs(cfg.style.out_dir, exist_ok=True)

logfolder = os.path.join(cfg.style.out_dir, cfg.expname)

os.makedirs(logfolder, exist_ok=True)
print("done create logfolder")

summary_writer = SummaryWriter(logfolder)

imageio.imwrite(
        f'{logfolder}/style_image.png',
        np.clip(style_img * 255.0, 0.0, 255.0).astype(np.uint8),
    )
min_depth = np.min(depth_style_img)
max_depth = np.max(depth_style_img)
depth_style_img = (depth_style_img - min_depth) / (max_depth - min_depth)
depth_style_img = np.repeat(depth_style_img[:, :, np.newaxis], 3, axis=2)
imageio.imwrite(
        f'{logfolder}/style_depth.png',
        np.clip(depth_style_img * 255.0, 0.0, 255.0).astype(np.uint8),
    )

os.makedirs(f"{logfolder}/imgs_vis", exist_ok=True)


with open(path.join(logfolder, "cfg.yaml"), "w") as f:
    OmegaConf.save(config=cfg, f=f)
    # Changed name to prevent errors
    shutil.copyfile(__file__, path.join(logfolder, "opt_frozen.py"))


cur_datadir = cfg.data.datadir
#cfg.data.datadir = os.path.join(cfg.style.out_dir, 'ckpt_rgb_no_view_pt')
if cfg.data.datasampler_type == "rays":
    cfg.data.datasampler_type = "images"
    train_dataset = get_train_dataset(cfg, is_stack=True)
else:
    train_dataset = get_train_dataset(cfg, is_stack=True)
cfg.data.datadir = cur_datadir
test_dataset = get_test_dataset(cfg, is_stack=True)
ndc_ray = test_dataset.ndc_ray
white_bg = test_dataset.white_bg
near_far = test_dataset.near_far


# init model.
print("Original DensityMode:", cfg.model.DensityMode)
cfg.model.DensityMode = 'general_MLP'
cfg.model.density_fea_pe = -1 
cfg.model.density_pos_pe = -1
cfg.model.density_view_pe = -1
cfg.model.density_t_pe = -1

# correct_density_dim = sum(cfg.model.density_n_comp)
# correct_app_dim = sum(cfg.model.app_n_comp)

# print(f"Original density_dim: {cfg.model.density_dim}, Corrected density_dim: {correct_density_dim}")
# print(f"Original app_dim: {cfg.model.app_dim}, Corrected app_dim: {correct_app_dim}")

# cfg.model.density_dim = correct_density_dim
# cfg.model.app_dim = correct_app_dim

print("Temporarily changed DensityMode to 'general_MLP' for model initialization.")

final_grid_size = [737, 593, 289] # Corresponds to X, Y, Z dimensions
final_time_grid = 300 # Corresponds to T dimension

aabb = train_dataset.scene_bbox.to(device)
HexPlane, reso_cur = init_model(cfg, aabb, near_far, device, grid_size_override=final_grid_size,
                                    time_grid_override=final_time_grid)
ic("Loaded ckpt: ", cfg.systems.ckpt)

assert os.path.isfile(cfg.systems.ckpt), "must specify a initial checkpoint"
checkpoint = torch.load(cfg.systems.ckpt, map_location=device)

# Load the state dict from the checkpoint file
checkpoint = torch.load(cfg.systems.ckpt, map_location=device)

HexPlane_Old = torch.load(cfg.systems.ckpt, map_location=device, weights_only=False)
print(f"Loaded a full model object of type: {type(HexPlane_Old)}")
state_dict = HexPlane_Old.state_dict()

missing_keys, unexpected_keys = HexPlane.load_state_dict(state_dict, strict=False)
    

HexPlane.add_fix_density_attr()
# reinitialize appearance function
# discard view-dependent rendering and apply a view-independent fitting on training views
HexPlane.turn_off_viewdep()

# freeze density function
#HexPlane.freeze_density()
#HexPlane.unfreeze_density()
HexPlane.freeze_time_planes_and_unfreeze_mlps_and_planes()

W, H = train_dataset.img_wh
style_img = prepocess_style(style_img,H,W)

style_h, style_w = style_img.shape[:2]


""" if cfg.style.fast:
    style_imgs_d = [cv2.resize(style_img, (style_w // 2, style_h // 2), cv2.INTER_AREA)]
    style_imgs_o = [torch.from_numpy(style_img).to(device=device)]
    style_imgs = [torch.from_numpy(m).to(device=device) for m in style_imgs_d]
else:
    style_imgs_o = [torch.from_numpy(style_img).to(device=device)]
    style_imgs = style_imgs_o """

global_start_time = datetime.now()

epoch_id = 0
epoch_size = None
batches_per_epoch = None
batch_size = None


""" if cfg.style.color_pre:
    cfg.style.loss_names = ["tcm_loss", "color_patch", "content_loss"]
    cfg.style.vgg_blocks = [2, 3, 4]
else:
    cfg.style.loss_names = ["tcm_loss"]
    cfg.style.vgg_blocks = [2, 3, 4]


if cfg.style.dataset_type == "neural3D_NDC":
    tmpl_ids = list(range(300))
elif cfg.style.dataset_type == "dnerf":
    tmpl_ids = list(range(120)) """

# init trainer.
style_img = torch.from_numpy(style_img).to(device=device)
depth_style_img = torch.from_numpy(depth_style_img).to(device=device)

print(style_img.shape)

trainer = StyleTrainer(
    HexPlane,
    cfg,
    reso_cur,
    train_dataset,
    test_dataset,
    summary_writer,
    logfolder,
    device,
    #style_imgs_o,
    #tmpl_ids,
    style_img,
    cfg.style.style_img[0]
)

if cfg.style.dataset_type == "neural3D_NDC":
    trainer.train(655000, "style")
elif cfg.style.dataset_type == "dnerf":
    trainer.train(25000, "style")
torch.save(HexPlane, os.path.join(logfolder, 'ckpt_style.pt'))

