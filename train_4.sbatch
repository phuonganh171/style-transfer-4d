#!/bin/bash
#SBATCH --job-name="train"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1,VRAM:48G
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=ALL
#SBATCH --output=/storage/user/vun/slurm/logs/slurm-%j.out
#export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128


module load cuda/11.8.0 

export NCCL_DEBUG=INFO
export HYDRA_FULL_ERROR=1
pwd; hostname; date
nvidia-smi

#python main.py config=config/dnerf_general.yaml
#python main.py config=config/nv3d.yaml


python train_style_3.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/hexplane_og/log/nv3d_cook_spinach_og-20250711-121357/nv3d_cook_spinach_og.th" style.ref_data_dir="ref_3" config="config/nv3d_style_2.yaml" data.datadir="./data/cook_spinach" expname="nv3d_cook_spinach_wall_normalize_reduce_style_freeze_time_planes_unfreeze_mlp_700_test"
python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref_2" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/geo/exp/nv3d_cook_spinach_wall_normalize_reduce_style_freeze_time_planes_unfreeze_mlp_700_test/ckpt_style.pt" render_only=True render_specific_time=True  
