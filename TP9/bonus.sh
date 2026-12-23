#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH -J tp9-bonus
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp9_env.sh
python -u zeroshot_chronos.py --model-id amazon/chronos-2 --fold 1 --cross-learning
python -u evaluate.py
