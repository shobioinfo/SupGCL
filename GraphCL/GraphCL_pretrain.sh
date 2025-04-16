#!/bin/bash
#$ -cwd
#$ -l node_q=1
#$ -l h_rt=15:00:00
#$ -j y
#$ -m abe
#$ -M oshima.sho.44a@st.kyoto-u.ac.jp
#$ -o /home/8/uu04598/logs/Breast/GraphCL_pretrain.log

# 必要なモジュールをロード
module load cuda/12.1.0
source ~/myenv/bin/activate

# 実行するスクリプト
python main.py --learning-rate 1e-4 --temperature 0.5 --proj-out-dim 64