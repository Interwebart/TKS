# Quick Start: Файн-тюнинг Qwen2.5-VL-8B

## Статус подготовки

✅ Датасет готов: 1664 записи в `dataset/lithology_qwen_format.json`
✅ Конфигурация готова: Добавлен датасет в `Qwen3-VL/qwen-vl-finetune/qwenvl/data/__init__.py`
✅ Скрипт обучения готов: `Qwen3-VL/qwen-vl-finetune/scripts/sft_lithology_8b.sh`
⏳ Flash-attention устанавливается...

## Проверка установки

```bash
cd Qwen3-VL
source venv_qwen_ft/bin/activate

# Проверка PyTorch и CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA devices: {torch.cuda.device_count()}')"

# Проверка датасета
python -c "import json; data = json.load(open('/home/dastrix/workspace/tauken/rlvr/dataset/lithology_qwen_format.json')); print(f'Dataset: {len(data)} records')"
```

## Запуск обучения

### Вариант 1: Автоматический скрипт

```bash
cd /home/dastrix/workspace/tauken/rlvr
./start_qwen_training.sh
```

### Вариант 2: Ручной запуск

```bash
cd /home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate

# Запуск обучения
bash scripts/sft_lithology_8b.sh
```

### Вариант 3: Запуск в фоне с логированием

```bash
cd /home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate

# Запуск в фоне
nohup bash scripts/sft_lithology_8b.sh > ../../training_lithology.log 2>&1 &

# Мониторинг
tail -f ../../training_lithology.log

# Проверка GPU
watch -n 1 nvidia-smi
```

## Параметры обучения

- **Модель:** Qwen/Qwen2.5-VL-8B-Instruct
- **GPU:** 1, 2, 3 (GPU 0 занята)
- **Batch size:** 2 × 3 GPUs × 4 grad_accum = 24 эффективный
- **Learning rate:** 1e-5
- **Epochs:** 3
- **Чекпоинты:** Каждые 200 шагов
- **Output:** `./output_lithology/`

## Мониторинг

### TensorBoard

```bash
# В отдельном терминале
cd /home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate
tensorboard --logdir=./output_lithology --port=6006
```

Откройте: http://localhost:6006

### Логи

```bash
# Логи обучения
tail -f /home/dastrix/workspace/tauken/rlvr/training_lithology.log

# GPU мониторинг
nvidia-smi -l 1
```

## Ожидаемое время

- **Шагов всего:** ~207 (1664 / 24 batch × 3 epochs)
- **Время:** ~3-6 часов (зависит от GPU)
- **Чекпоинты:** 2 (на шагах 200 и 207)

## После обучения

Модель будет сохранена в:
```
Qwen3-VL/qwen-vl-finetune/output_lithology/
├── checkpoint-200/
└── checkpoint-207/  (финальная модель)
```

## Использование обученной модели

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import torch

# Загрузка
model_path = "/home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune/output_lithology/checkpoint-207"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0"
)
processor = AutoProcessor.from_pretrained(model_path)

# Inference
image = Image.open("path/to/core.jpg")
messages = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "text", "text": "Опиши литологию керна. Скважина: ZHS_001_25, интервал: 58.5-66.3м."}
    ]
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

output = model.generate(**inputs, max_new_tokens=512)
result = processor.decode(output[0], skip_special_tokens=True)
print(result)
```

## Troubleshooting

### OOM Error
```bash
# Уменьшите batch size в scripts/sft_lithology_8b.sh
batch_size=1  # вместо 2
```

### Slow training
```bash
# Проверьте flash-attention
python -c "import flash_attn; print('Flash-attn OK')"
```

### Process killed
```bash
# Проверьте процессы на GPU 1,2,3
nvidia-smi

# Убедитесь, что CUDA_VISIBLE_DEVICES правильно установлен
echo $CUDA_VISIBLE_DEVICES  # должно быть 1,2,3
```
