#!/bin/bash
#SBATCH --job-name="train"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1,VRAM:48G
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --mail-type=ALL
#SBATCH --output=/storage/user/vun/slurm/logs/slurm-%j.out
#export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128


module load cuda/11.8.0

export NCCL_DEBUG=INFO
export HYDRA_FULL_ERROR=1
pwd; hostname; date
nvidia-smi

#python main.py config=config/dnerf_slim.yaml
#python main.py config=config/nv3d.yaml
#python train_style.py systems.ckpt="log/nv3d_flame_salmon_test-20241209-210309/nv3d_flame_salmon_test.th" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="stylize/neural3D_NDC/flame_steak/flame_steak_scream/nv3d_flame_salmon_style_pearl_zoe/ckpt_style.pt" render_only=True 
#python train_style.py systems.ckpt="log/nv3d_flame_salmon_test-20241209-210309/nv3d_flame_salmon_test.th" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
