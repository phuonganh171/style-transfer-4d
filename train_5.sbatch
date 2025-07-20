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

#python main.py config=config/dnerf_general.yaml
#python main.py config=config/nv3d.yaml

#python train_style_2.py systems.ckpt="logs/dnerf_general_hook-20250207-014011/dnerf_general_hook.th" style.ref_data_dir="ref_dnerf" config="config/dnerf_style.yaml"
#python train_style_2.py systems.ckpt="stylize/dnerf/flame_steak/flame_steak_scream/dnerf_style_hook_only_depth_5000_test_17/ckpt_style.pt" style.ref_data_dir="ref_dnerf" config="config/dnerf_style.yaml"

#python train_style_2.py systems.ckpt="log/nv3d_flame_salmon_scale_gradient_linear-20250130-001635/nv3d_flame_salmon_scale_gradient_linear.th" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style_2.py systems.ckpt="nv3d_ckpt/nv3d/flame_salmon/nv3d.th" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/flame_steak/flame_steak_scream/nv3d_flame_salmon_style_only_depth_2000_tv_depth_loss_depth_content_wall/ckpt_style.pt" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style_2.py systems.ckpt="stylize/neural3D_NDC/coffee_martini/pearl/nv3d_coffee_martini_only_depth_wsg_demo_wall/ckpt_style.pt" style.ref_data_dir="ref" config="config/nv3d_style.yaml"
#python train_style_2_2.py systems.ckpt="nv3d_ckpt/nv3d/flame_salmon/nv3d.th" style.ref_data_dir="ref" config="config/nv3d_style.yaml"


#python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref_dnerf" systems.ckpt="stylize/dnerf/flame_steak/flame_steak_scream/dnerf_style_hook_depth_first_5000_test_17_pearl/ckpt_style.pt" render_only=True 
#python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/arf/demo/nv3d_flame_salmon_leaf/ckpt_style.pt" render_only=True render_specific_time=True


#python ref_npr_train_style_2.py systems.ckpt="nv3d_ckpt/nv3d/cook_spinach/nv3d.th" style.ref_data_dir="ref_refnpr" config="config/nv3d_style.yaml"

#python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/ref_npr/pearl/lego_refnpr_wall/ckpt_style.pt" render_only=True render_specific_time=True

#python main.py config="config/dnerf_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/ref_npr/pearl/dnerf_style_warrior_arf_wall/ckpt_style.pt" render_only=True render_specific_time=True

#python arf_train_style_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/flame_steak/flame_steak_scream/nv3d_flame_salmon_style_only_depth_2000_tv_depth_loss_depth_content_wall/ckpt_style.pt" style.ref_data_dir="ref_arf" config="config/nv3d_style.yaml"
#python arf_train_style_2_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/dnerf/flame_steak/demo/dnerf_style_lego_only_depth_flower/ckpt_style.pt" style.ref_data_dir="ref_arf_2" config="config/dnerf_style_2.yaml"



# python ref_npr_train_style_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/nv3d_ckpt/nv3d/cut_roasted_beef/nv3d.th" style.ref_data_dir="ref_refnpr_5" config="config/nv3d_style.yaml" expname="cut_roasted_beef_refnpr_2"
# python ref_npr_train_style_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/nv3d_ckpt/nv3d/cut_roasted_beef/nv3d.th" style.ref_data_dir="ref_refnpr_6" config="config/nv3d_style.yaml" expname="cut_roasted_beef_refnpr_12"
# python ref_npr_train_style_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/nv3d_ckpt/nv3d/cut_roasted_beef/nv3d.th" style.ref_data_dir="ref_refnpr_7" config="config/nv3d_style.yaml" expname="cut_roasted_beef_refnpr_14"
# python ref_npr_train_style_2.py systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/nv3d_ckpt/nv3d/cut_roasted_beef/nv3d.th" style.ref_data_dir="ref_refnpr_8" config="config/nv3d_style.yaml" expname="cut_roasted_beef_refnpr_17"

#imgs_path_all
#imgs_test_all
#nv3d
#arf
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/coffee_martini_refnpr_2/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/coffee_martini_refnpr_12/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/coffee_martini_refnpr_14/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/coffee_martini_refnpr_17/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_path

# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/coffee_martini_refnpr_2/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/coffee_martini_refnpr_12/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/coffee_martini_refnpr_14/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/coffee_martini_refnpr_17/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_test

# #
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cook_spinach_refnpr_2/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cook_spinach_refnpr_12/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cook_spinach_refnpr_14/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cook_spinach_refnpr_17/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_path

# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cook_spinach_refnpr_2/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cook_spinach_refnpr_12/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cook_spinach_refnpr_14/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cook_spinach_refnpr_17/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_test

# #
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cut_roasted_beef_refnpr_2/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cut_roasted_beef_refnpr_12/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cut_roasted_beef_refnpr_14/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cut_roasted_beef_refnpr_17/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_path

# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cut_roasted_beef_refnpr_2/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cut_roasted_beef_refnpr_12/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cut_roasted_beef_refnpr_14/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/cut_roasted_beef_refnpr_17/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_test

# #
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_salmon_refnpr_2/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_salmon_refnpr_12/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_salmon_refnpr_14/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_salmon_refnpr_17/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_path

# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_salmon_refnpr_2/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_salmon_refnpr_12/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_salmon_refnpr_14/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_salmon_refnpr_17/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_test

# #
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_steak_refnpr_2/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_steak_refnpr_12/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_steak_refnpr_14/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_steak_refnpr_17/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_path

# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_steak_refnpr_2/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_steak_refnpr_12/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_steak_refnpr_14/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/flame_steak_refnpr_17/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_test

# #
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/sear_steak_refnpr_2/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/sear_steak_refnpr_12/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/sear_steak_refnpr_14/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_path
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/sear_steak_refnpr_17/imgs_path_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_path

# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/sear_steak_refnpr_2/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/2.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/sear_steak_refnpr_12/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/12.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/sear_steak_refnpr_14/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/14.jpg --output_dir lpips_score_test
# python lpips_score.py --img_folder /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/stylize/neural3D_NDC/ref_npr/pearl/sear_steak_refnpr_17/imgs_test_all/rgbd  --style_image /home/stud/vun/storage/user/vun/arf/ARF/HexPlane/data/style/style120/17.jpg --output_dir lpips_score_test


python main.py config="config/nv3d_style.yaml" style.ref_data_dir="ref" systems.ckpt="/home/stud/vun/storage/user/vun/arf/ARF/HexPlane/baselines/refnpr_nv3d_new/cook_spinach_refnpr_14/ckpt_style.pt" render_only=True render_train=True render_test=False render_path=False render_specific_time=False


