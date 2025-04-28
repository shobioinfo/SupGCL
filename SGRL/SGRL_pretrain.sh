#!/bin/bash
#$ -cwd
#$ -l node_q=1
#$ -l h_rt=24:00:00
#$ -j y
#$ -m abe
#$ -M oshima.sho.44a@st.kyoto-u.ac.jp
#$ -o /home/8/uu04598/logs/Breast/SGRL_pretrain.log

# 必要なモジュールをロード
module load cuda/12.1.0
source ~/myenv/bin/activate

# 実行するスクリプト
python main.py --hidden-channels 64 --proj-dim 64 --lr-online 2.39e-4 --lr-target 2.39e-4 --global-hop 3 --batch-size 4 --num-epochs 3000