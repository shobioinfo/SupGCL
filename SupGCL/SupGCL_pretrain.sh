#!/bin/bash
#$ -cwd
#$ -l node_h=1
#$ -l h_rt=24:00:00
#$ -j y
#$ -m abe
#$ -M oshima.sho.44a@st.kyoto-u.ac.jp
#$ -o /home/8/uu04598/logs/Breast/SupGCL_pretrain.log

# Load required modules
module load cuda/12.1.0
source ~/myenv/bin/activate

# Execute script
python main.py --epochs 1