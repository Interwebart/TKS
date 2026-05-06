#!/bin/bash
cd /home/dastrix/workspace/tauken/rlvr
source /home/dastrix/workspace/tauken/rlvr/Qwen3-VL/venv_qwen_ft/bin/activate
export CUDA_VISIBLE_DEVICES=3
python run_report.py -o gpu3 \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/0.0-7.9.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/7.9-15.5.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/15.5-23.0.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/23.0-28.6.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/28.6-34.2.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/34.2-39.8.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/39.8-45.4.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/45.4-50.9.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/50.9-56.6.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/56.6-62.3.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/62.3-67.8.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/67.8-73.5.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/73.5-79.1.JPG" \
  "dataset/zhsb/13. ZHS_012_25/photo/cut/79.1-84.7.JPG"
