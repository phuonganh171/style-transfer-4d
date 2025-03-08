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

#python train_style_3.py systems.ckpt="dnerf_ckpt/dnerf/lego/dnerf.th" style.ref_data_dir="ref_dnerf" config="config/dnerf_style.yaml"
#python train_style.py systems.ckpt="logs/dnerf_general_hook-20250207-014011/dnerf_general_hook.th" style.ref_data_dir="ref_dnerf" config="config/dnerf_style.yaml"
#python train_style.py systems.ckpt="stylize/dnerf/flame_steak/flame_steak_scream/dnerf_style_hook_only_depth_5000_test_17/ckpt_style.pt" style.ref_data_dir="ref_dnerf" config="config/dnerf_style.yaml"

#python train_style.py systems.ckpt="log/nv3d_flame_salmon_scale_gradient_linear-20250130-001635/nv3d_flame_salmon_scale_gradient_linear.th" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style.py systems.ckpt="nv3d_ckpt/nv3d/flame_salmon/nv3d.th" style.ref_data_dir="ref" config="config/nv3d_style_4.yaml"
#python train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/flame_steak/flame_steak_scream/nv3d_flame_salmon_style_only_depth_2000_tv_depth_loss_depth_content_wall/ckpt_style.pt" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style.py systems.ckpt="stylize/neural3D_NDC/coffee_martini/pearl/nv3d_coffee_martini_only_depth_wsg_demo_wall/ckpt_style.pt" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
python train_style_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/log/nv3d_flame_salmon_test-20250303-195720/nv3d_flame_salmon_test.th" style.ref_data_dir="ref" config="config/nv3d_style_4.yaml"


#python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="stylize/neural3D_NDC/flame_steak/flame_steak_scream/nv3d_flame_salmon_style_first_depth_2000_scale_grad_x8_tv_depth_loss_depth_content_color_600/ckpt_style.pt" render_only=True 
#python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref_dnerf" systems.ckpt="stylize/dnerf/flame_steak/flame_steak_scream/dnerf_style_hook_depth_first_5000_test_17_pearl/ckpt_style.pt" render_only=True 
#python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/demo/cook_spinach/pearl/nv3d_flame_salmon_style_first_depth_2000_tv_depth_loss_depth_content_color_600/ckpt_style.pt" render_only=True render_specific_time=True


#python ref_npr_train_style.py systems.ckpt="nv3d_ckpt/nv3d/flame_steak/nv3d.th" style.ref_data_dir="ref_refnpr_2" config="config/nv3d_style_4.yaml"
#python ref_npr_train_style.py systems.ckpt="dnerf_ckpt/dnerf/hellwarrior/dnerf.th" style.ref_data_dir="ref_refnpr_3" config="config/dnerf_style_3.yaml"


#python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/ref_npr/pearl/lego_refnpr_pearl/ckpt_style.pt" render_only=True render_specific_time=True

#python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/arf/arf/dnerf_style_warrior_arf_wall/ckpt_style.pt" render_only=True render_specific_time=True

#python arf_train_style.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/coffee_martini/pearl/nv3d_cook_spinach_only_depth_demo_flower/ckpt_style.pt" style.ref_data_dir="ref_arf" config="config/nv3d_style_4.yaml"
#python arf_train_style_2.py systems.ckpt="dnerf_ckpt/dnerf/hellwarrior/dnerf.th" style.ref_data_dir="ref_arf_2" config="config/dnerf_style_3.yaml"

#python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/demo/dnerf_style_warrior_pearl_color/ckpt_style.pt" render_only=True render_specific_time=True
#python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/ref_npr/pearl/warrior_refnpr_skull/ckpt_style.pt" render_only=True render_specific_time=True

#python arf_train_style_4.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/demo/cook_spinach/pearl/nv3d_flame_steak_only_depth_demo_skull/ckpt_style.pt" style.ref_data_dir="ref_arf_4" config="config/nv3d_style_4.yaml"

#python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/demo/cook_spinach/pearl/nv3d_cook_spinach_demo_star_color/ckpt_style.pt" render_only=True render_specific_time=True










