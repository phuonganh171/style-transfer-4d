#!/bin/bash
#SBATCH --partition=DEADLINE
#SBATCH --comment=iccv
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

#python train_style.py systems.ckpt="logs/dnerf_general_hook-20250207-014011/dnerf_general_hook.th" style.ref_data_dir="ref_dnerf" config="config/dnerf_style.yaml"
#python train_style.py systems.ckpt="stylize/dnerf/flame_steak/flame_steak_scream/dnerf_style_hook_only_depth_5000_test_17/ckpt_style.pt" style.ref_data_dir="ref_dnerf" config="config/dnerf_style.yaml"
#python train_style.py systems.ckpt="dnerf_ckpt/dnerf/trex/dnerf.th" style.ref_data_dir="ref_dnerf" config="config/dnerf_style.yaml"


#python train_style.py systems.ckpt="" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
python train_style.py systems.ckpt="nv3d_ckpt/nv3d/flame_steak/nv3d.th" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/flame_steak/flame_steak_scream/nv3d_flame_salmon_style_only_depth_2000_tv_depth_loss_depth_content_wall/ckpt_style.pt" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style.py systems.ckpt="stylize/neural3D_NDC/coffee_martini/pearl/nv3d_coffee_martini_only_depth_wsg_demo_wall/ckpt_style.pt" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/log/nv3d_flame_salmon_test-20250303-195720/nv3d_flame_salmon_test.th" style.ref_data_dir="ref" config="config/nv3d_style.yaml"

#python train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/flame_steak/flame_steak_scream/nv3d_flame_salmon_style_pearl/ckpt_style.pt" style.ref_data_dir="ref" config="config/nv3d_style.yaml"


#python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/arf/arf/nv3d_cook_spinach_style_arf_star/ckpt_style.pt" render_only=True 
#python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref_dnerf" systems.ckpt="stylize/dnerf/flame_steak/flame_steak_scream/dnerf_style_hook_depth_first_5000_test_17_pearl/ckpt_style.pt" render_only=True 

#python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/coffee_martini/pearl/nv3d_flame_salmon_new_ckpt_only_depth_no_gradient_demo_pearl/ckpt_style.pt" render_only=True render_specific_time=True


#python ref_npr_train_style.py systems.ckpt="nv3d_ckpt/nv3d/sear_steak/nv3d.th" style.ref_data_dir="ref_refnpr" config="config/nv3d_style.yaml"
#python ref_npr_train_style.py systems.ckpt="dnerf_ckpt/dnerf/hellwarrior/dnerf.th" style.ref_data_dir="ref_refnpr" config="config/dnerf_style.yaml"


#python arf_train_style.py systems.ckpt="nv3d_ckpt/nv3d/cook_spinach/nv3d.th" style.ref_data_dir="ref_arf" config="config/nv3d_style.yaml"

#python arf_train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/coffee_martini/pearl/nv3d_cook_spinach_only_depth_demo_star/ckpt_style.pt" style.ref_data_dir="ref_arf" config="config/nv3d_style.yaml"
#python arf_train_style_2.py systems.ckpt="dnerf_ckpt/dnerf/hellwarrior/dnerf.th" style.ref_data_dir="ref_arf_2" config="config/dnerf_style_3.yaml"
#python arf_train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/demo/dnerf_style_warrior_only_depth_skull/ckpt_style.pt" style.ref_data_dir="ref_arf" config="config/dnerf_style.yaml"

#python arf_train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/demo/dnerf_style_trex_only_depth_pearl/ckpt_style.pt" style.ref_data_dir="ref_arf" config="config/dnerf_style.yaml"
#python arf_train_style_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/demo/dnerf_style_trex_only_depth_wall/ckpt_style.pt" style.ref_data_dir="ref_arf_2" config="config/dnerf_style_2.yaml"
#python arf_train_style_3.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/demo/dnerf_style_trex_only_depth_skull/ckpt_style.pt" style.ref_data_dir="ref_arf_3" config="config/dnerf_style_3.yaml"

#python ref_npr_train_style.py systems.ckpt="dnerf_ckpt/dnerf/trex/dnerf.th" style.ref_data_dir="ref_refnpr" config="config/dnerf_style_4.yaml"
#python ref_npr_train_style.py systems.ckpt="dnerf_ckpt/dnerf/trex/dnerf.th" style.ref_data_dir="ref_refnpr_2" config="config/dnerf_style_5.yaml"
#python ref_npr_train_style.py systems.ckpt="dnerf_ckpt/dnerf/trex/dnerf.th" style.ref_data_dir="ref_refnpr_3" config="config/dnerf_style_6.yaml"

