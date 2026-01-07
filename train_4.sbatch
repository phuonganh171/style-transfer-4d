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


python train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/dnerf_ckpt/dnerf/hellwarrior/dnerf.th" style.ref_data_dir="ref_config/ref" config="config/dnerf_style.yaml" data.datadir="./data/dnerf_data/hellwarrior" expname="dnerf_hellwarrior_3dv_wall_10_depth_loss_iter_26500_3"
python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref_config/ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/3dv/exp/dnerf_hellwarrior_3dv_wall_10_depth_loss_iter_26500_3/ckpt_style.pt" render_only=True render_specific_

python train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/dnerf_ckpt/dnerf/hellwarrior/dnerf.th" style.ref_data_dir="ref_config/ref_2" config="config/dnerf_style.yaml" data.datadir="./data/dnerf_data/hellwarrior" expname="dnerf_hellwarrior_3dv_pearl_10_depth_loss_iter_26500_3"
python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref_config/ref_2" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/3dv/exp/dnerf_hellwarrior_3dv_pearl_10_depth_loss_iter_26500_3/ckpt_style.pt" render_only=True render_specific_time=True  

python train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/dnerf_ckpt/dnerf/hellwarrior/dnerf.th" style.ref_data_dir="ref_config/ref_3" config="config/dnerf_style.yaml" data.datadir="./data/dnerf_data/hellwarrior" expname="dnerf_hellwarrior_3dv_skull_10_depth_loss_iter_26500_3"
python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref_config/ref_3" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/3dv/exp/dnerf_hellwarrior_3dv_skull_10_depth_loss_iter_26500_3/ckpt_style.pt" render_only=True render_specific_time=True  
