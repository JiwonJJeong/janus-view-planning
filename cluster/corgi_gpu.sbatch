#!/bin/bash
#SBATCH --job-name=df_corgi
#SBATCH --partition=preempt_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/corgi_%x_%j.out
#SBATCH --error=logs/corgi_%x_%j.err
# One seed of vanilla + planner with Stable Diffusion 1.5 and CLIP.
# usage (from ~/dreamfusion_planner): sbatch --export=ALL,DF_SEEDS=0 cluster/corgi_gpu.sbatch
cd ~/dreamfusion_planner
export HF_HOME=~/dreamfusion_planner/hf HF_HUB_OFFLINE=1
export DF_OUT=results/corgi/s${DF_SEEDS}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
envgpu/bin/python cluster/corgi_gpu.py
