#!/bin/bash
#
# Скрипт для запуска файн-тюнинга Qwen2.5-VL-8B на датасете литологии
#

set -e

echo "🚀 Запуск файн-тюнинга Qwen3-VL-8B на датасете литологии"
echo "=========================================================="

# Переход в директорию обучения
cd Qwen3-VL/qwen-vl-finetune

# Активация окружения
echo "📦 Активация виртуального окружения..."
source ../venv_qwen_ft/bin/activate

# Проверка CUDA
echo "🔍 Проверка CUDA..."
python -c "import torch; print(f'✅ CUDA available: {torch.cuda.is_available()}'); print(f'📊 CUDA devices: {torch.cuda.device_count()}')"

# Проверка датасета
echo "🔍 Проверка датасета..."
python -c "
import json
data = json.load(open('/home/dastrix/workspace/tauken/rlvr/dataset/lithology_qwen_format.json'))
print(f'✅ Датасет загружен: {len(data)} записей')
"

# Создание output директории
mkdir -p output_lithology_qwen3

# Запуск обучения
echo "🏋️  Запуск обучения..."
bash scripts/sft_lithology_8b.sh

echo "✅ Готово!"
