# ✅ Настройка файн-тюнинга Qwen2.5-VL-8B ЗАВЕРШЕНА

## 📊 Обзор

Все готово для запуска файн-тюнинга модели Qwen2.5-VL-8B-Instruct на датасете литологических описаний керна месторождения Жосабай.

## ✅ Что сделано

### 1. Датасет с описаниями от Claude
- ✅ 1664 записи с профессиональными описаниями от Claude Sonnet 4
- ✅ Файл: `dataset/lithology_dataset_claude.jsonl`
- ✅ Стоимость: ~$22
- ✅ Качество: Детальные структурированные описания

### 2. Конвертация в формат Qwen3-VL
- ✅ Датасет конвертирован: `dataset/lithology_qwen_format.json`
- ✅ Формат: JSON с абсолютными путями к изображениям
- ✅ Скрипт: `convert_to_qwen_format.py`

### 3. Репозиторий Qwen3-VL
- ✅ Склонирован: `Qwen3-VL/`
- ✅ Виртуальное окружение: `Qwen3-VL/venv_qwen_ft/`
- ✅ Датасет зарегистрирован в `qwenvl/data/__init__.py`

### 4. Зависимости (установлены)
- ✅ PyTorch 2.6.0 + CUDA 12.4
- ✅ transformers 4.57.6
- ✅ deepspeed 0.18.4
- ✅ accelerate 1.12.0
- ✅ peft 0.18.1
- ✅ tensorboard 2.20.0
- ⏳ flash-attn (устанавливается в фоне)

### 5. Скрипты обучения
- ✅ Основной скрипт: `Qwen3-VL/qwen-vl-finetune/scripts/sft_lithology_8b.sh`
- ✅ Автостарт: `start_qwen_training.sh`
- ✅ GPU 1, 2, 3 (GPU 0 занята)
- ✅ DeepSpeed ZeRO-2
- ✅ BF16 precision

### 6. Документация
- ✅ Подробная инструкция: `QWEN_FINETUNING_README.md`
- ✅ Быстрый старт: `QUICK_START.md`
- ✅ Этот файл: `SETUP_COMPLETE.md`

## 🚀 Запуск обучения

### Простой способ

```bash
cd /home/dastrix/workspace/tauken/rlvr
./start_qwen_training.sh
```

### Ручной способ

```bash
cd Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate
bash scripts/sft_lithology_8b.sh
```

### В фоне с логами

```bash
cd Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate
nohup bash scripts/sft_lithology_8b.sh > ../../training_lithology.log 2>&1 &

# Мониторинг
tail -f ../../training_lithology.log
nvidia-smi -l 1
```

## 📈 Параметры обучения

| Параметр | Значение |
|----------|----------|
| Модель | Qwen/Qwen2.5-VL-8B-Instruct |
| Dataset | lithology_core (1664 записей) |
| GPU | 1, 2, 3 |
| Batch size (per device) | 2 |
| Gradient accumulation | 4 |
| Effective batch size | 24 |
| Learning rate | 1e-5 |
| Epochs | 3 |
| Max pixels | 50176 |
| Model max length | 4096 |
| Precision | BF16 |
| DeepSpeed | ZeRO-2 |
| Save steps | 200 |
| Logging steps | 10 |

## ⏱️ Ожидаемые характеристики

- **Всего шагов:** ~207 (1664 / 24 × 3)
- **Время обучения:** 3-6 часов
- **Чекпоинты:** 2 (шаги 200, 207)
- **Размер чекпоинта:** ~16-20 GB
- **VRAM:** ~24-30 GB на каждую GPU
- **Output dir:** `Qwen3-VL/qwen-vl-finetune/output_lithology/`

## 📁 Структура файлов

```
rlvr/
├── dataset/
│   ├── lithology_dataset.jsonl                 # Оригинальный датасет
│   ├── lithology_dataset_claude.jsonl          # Датасет с Claude
│   ├── lithology_qwen_format.json              # Формат Qwen3-VL ⭐
│   └── zhsb/                                   # Изображения
│
├── Qwen3-VL/
│   ├── venv_qwen_ft/                           # Виртуальное окружение
│   └── qwen-vl-finetune/
│       ├── scripts/
│       │   ├── sft_lithology_8b.sh             # Скрипт обучения ⭐
│       │   └── zero2.json                       # DeepSpeed config
│       ├── qwenvl/
│       │   ├── data/__init__.py                # Датасет конфиг ⭐
│       │   └── train/train_qwen.py             # Training entry point
│       └── output_lithology/                   # Output (создастся) ⭐
│
├── convert_to_qwen_format.py                   # Конвертация датасета
├── start_qwen_training.sh                      # Автостарт ⭐
├── QWEN_FINETUNING_README.md                   # Подробная документация
├── QUICK_START.md                              # Быстрый старт
└── SETUP_COMPLETE.md                           # Этот файл
```

## 🔍 Проверка готовности

```bash
# 1. Проверка PyTorch и CUDA
cd Qwen3-VL && source venv_qwen_ft/bin/activate
python -c "import torch; print(f'✅ PyTorch: {torch.__version__}'); print(f'✅ CUDA: {torch.cuda.is_available()}'); print(f'✅ GPUs: {torch.cuda.device_count()}')"

# 2. Проверка датасета
python -c "import json; data=json.load(open('../dataset/lithology_qwen_format.json')); print(f'✅ Dataset: {len(data)} records')"

# 3. Проверка flash-attn (опционально)
python -c "try:
    import flash_attn
    print('✅ Flash-attn installed')
except:
    print('⚠️  Flash-attn not installed (optional but recommended)')"

# 4. Проверка свободных GPU
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
```

## 📊 Мониторинг

### TensorBoard

```bash
cd Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate
tensorboard --logdir=./output_lithology --port=6006
```

URL: http://localhost:6006

### Логи

```bash
# Логи обучения
tail -f training_lithology.log

# GPU использование
watch -n 1 nvidia-smi

# Процессы Python
ps aux | grep train_qwen.py
```

## 🎯 После обучения

Финальная модель будет в:
```
Qwen3-VL/qwen-vl-finetune/output_lithology/checkpoint-207/
```

### Тестирование модели

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import torch

model_path = "Qwen3-VL/qwen-vl-finetune/output_lithology/checkpoint-207"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0"
)
processor = AutoProcessor.from_pretrained(model_path)

# Test on new image
image = Image.open("dataset/zhsb/ZHS_001_25/photo/wet/58.5-66.3.JPG")
messages = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "text", "text": "Опиши литологию керна. Скважина: ZHS_001_25, интервал: 58.5-66.3м."}
    ]
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda:0")

output = model.generate(**inputs, max_new_tokens=512, temperature=0.7)
result = processor.decode(output[0], skip_special_tokens=True)
print(result)
```

## ⚠️ Возможные проблемы

### 1. Out of Memory
```bash
# Решение: уменьшить batch_size
# В scripts/sft_lithology_8b.sh измените:
batch_size=1  # вместо 2
```

### 2. Flash-attn не установлен
```bash
# Необязательно, но ускоряет обучение
source venv_qwen_ft/bin/activate
pip install flash-attn --no-build-isolation
```

### 3. GPU 0 используется
```bash
# Проверьте, что в скрипте установлено:
export CUDA_VISIBLE_DEVICES=1,2,3
```

### 4. Transformers dev version не установлена
```bash
# Установите из git
pip install git+https://github.com/huggingface/transformers.git
```

## 📞 Полезные команды

```bash
# Остановить обучение
pkill -f train_qwen.py

# Продолжить с чекпоинта
# В scripts/sft_lithology_8b.sh добавьте:
# --resume_from_checkpoint output_lithology/checkpoint-200

# Проверить размер output
du -sh Qwen3-VL/qwen-vl-finetune/output_lithology

# Удалить старые чекпоинты
rm -rf Qwen3-VL/qwen-vl-finetune/output_lithology/checkpoint-200
```

## ✅ Готово к запуску!

Все установлено и настроено. Можно запускать обучение:

```bash
./start_qwen_training.sh
```

Удачи! 🚀
