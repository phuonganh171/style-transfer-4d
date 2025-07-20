#!/bin/bash
#SBATCH --job-name="train"
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1,VRAM:48G
#SBATCH --mem=84G
#SBATCH --time=1-00:00:00
#SBATCH --mail-type=ALL
#SBATCH --output=/storage/user/vun/slurm/logs/slurm-%j.out
#export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128


module load cuda/11.8.0

export NCCL_DEBUG=INFO
export HYDRA_FULL_ERROR=1
pwd; hostname; date
nvidia-smi

python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/baselines/refnpr_nv3d_new/flame_salmon_refnpr_2/ckpt_style.pt" render_only=True render_train=True render_test=False render_path=False render_specific_time=False


