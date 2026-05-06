#!/bin/bash
cd /home/dastrix/workspace/tauken/rlvr
source /home/dastrix/workspace/tauken/rlvr/Qwen3-VL/venv_qwen_ft/bin/activate
export CUDA_VISIBLE_DEVICES=3
python run_report.py --paired -o paired_A \
  "dataset/zhsb/26. ZHS_027_25" \
  "dataset/zhsb/28. ZHS_030_25" \
  "dataset/zhsb/18. ZHS_003_25"
