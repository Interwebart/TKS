# Файн-тюнинг Qwen2.5-VL-8B на датасете литологии керна

## Обзор

Этот гайд описывает процесс файн-тюнинга модели Qwen2.5-VL-8B-Instruct на датасете с литологическими описаниями керна месторождения Жосабай.

## Структура проекта

```
rlvr/
├── dataset/
│   ├── lithology_dataset.jsonl           # Оригинальный датасет (экспертные описания)
│   ├── lithology_dataset_claude.jsonl    # Датасет с описаниями Claude
│   ├── lithology_qwen_format.json        # Датасет в формате Qwen3-VL
│   └── zhsb/                             # Изображения керна
├── Qwen3-VL/                             # Репозиторий Qwen3-VL
│   ├── venv_qwen_ft/                     # Виртуальное окружение для обучения
│   └── qwen-vl-finetune/
│       ├── scripts/
│       │   └── sft_lithology_8b.sh       # Скрипт обучения
│       └── qwenvl/data/__init__.py       # Конфигурация датасета
└── convert_to_qwen_format.py             # Скрипт конвертации датасета
```

## Данные

### Формат данных Qwen3-VL

Датасет конвертирован в следующий формат:

```json
{
  "image": "/absolute/path/to/image.JPG",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\nОпиши литологию керна на данном снимке. Скважина: ZHS_001_25, интервал: 58.5-66.3м."
    },
    {
      "from": "gpt",
      "value": "Андезитовые порфириты зеленовато-серого цвета..."
    }
  ]
}
```

### Статистика датасета

- **Всего записей:** 1664
- **Уникальных скважин:** 28
- **Типы фото:** wet (585), dry (583), cut (496)
- **Средняя длина описания:** ~1154 символа

## Настройка окружения

### 1. Создание виртуального окружения

```bash
cd Qwen3-VL
python -m venv venv_qwen_ft
source venv_qwen_ft/bin/activate
```

### 2. Установка зависимостей

```bash
# PyTorch с CUDA 12.4
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# Остальные зависимости
pip install transformers==4.57.0.dev0
pip install deepspeed==0.17.1
pip install flash-attn==2.7.4.post1
pip install triton==3.2.0
pip install accelerate==1.7.0
pip install peft==0.17.1
pip install tensorboard tqdm pillow
```

### 3. Проверка CUDA

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA devices: {torch.cuda.device_count()}')"
```

## Конфигурация обучения

### Параметры модели

- **Модель:** `Qwen/Qwen2.5-VL-8B-Instruct`
- **Метод:** Full fine-tuning (tune_mm_mlp + tune_mm_llm)
- **Precision:** BF16

### Гиперпараметры

- **Learning rate:** 1e-5
- **Batch size:** 2 per device × 3 GPUs = 6
- **Gradient accumulation:** 4 steps
- **Effective batch size:** 6 × 4 = 24
- **Epochs:** 3
- **Max pixels:** 50176
- **Min pixels:** 784
- **Model max length:** 4096

### Используемые GPU

- **GPU 1, 2, 3** (GPU 0 занята другой задачей)
- **DeepSpeed ZeRO-2** для оптимизации памяти

## Запуск обучения

### 1. Активация окружения

```bash
cd Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate
```

### 2. Запуск обучения

```bash
# Обычный запуск
bash scripts/sft_lithology_8b.sh

# Запуск в фоне с логированием
nohup bash scripts/sft_lithology_8b.sh > training_lithology.log 2>&1 &

# Мониторинг прогресса
tail -f training_lithology.log
```

### 3. Мониторинг с TensorBoard

```bash
# В отдельном терминале
tensorboard --logdir=./output_lithology --port=6006
```

Откройте в браузере: http://localhost:6006

## Оценка времени обучения

### Расчёт

- **Шаги на эпоху:** 1664 / 24 (effective batch) ≈ 69 шагов
- **Всего шагов:** 69 × 3 epochs = 207 шагов
- **Время на шаг:** ~30-60 сек (зависит от GPU)
- **Общее время:** ~3-6 часов

### Чекпоинты

- Сохранение каждые 200 шагов
- Всего чекпоинтов: ~1-2
- Хранится максимум 2 последних чекпоинта

## Выходные данные

### Структура output_lithology/

```
output_lithology/
├── checkpoint-200/           # Первый чекпоинт
│   ├── config.json
│   ├── model.safetensors
│   └── ...
├── checkpoint-207/           # Финальный чекпоинт
├── runs/                     # TensorBoard логи
└── trainer_state.json
```

## Использование обученной модели

### Загрузка модели

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image

# Загрузка файн-тюненной модели
model_path = "./output_lithology/checkpoint-207"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)

# Inference
image = Image.open("path/to/core_sample.jpg")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "Опиши литологию керна на данном снимке. Скважина: ZHS_001_25, интервал: 58.5-66.3м."}
        ]
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

output = model.generate(**inputs, max_new_tokens=512)
result = processor.decode(output[0], skip_special_tokens=True)
print(result)
```

## Troubleshooting

### Out of Memory (OOM)

1. Уменьшите `batch_size` с 2 до 1
2. Увеличьте `gradient_accumulation_steps`
3. Используйте ZeRO-3 вместо ZeRO-2

### Slow Training

1. Проверьте, что flash-attention установлен
2. Убедитесь, что используется BF16
3. Проверьте `gradient_checkpointing`

### Wandb Errors

Если не хотите использовать wandb:
```bash
# В скрипте измените:
--report_to tensorboard
```

## Дополнительные опции

### LoRA Fine-tuning (экономия памяти)

Если нужно сэкономить память, используйте LoRA:

```bash
# Создайте новый скрипт с добавлением:
--lora_enable True \
--lora_r 128 \
--lora_alpha 256 \
--lora_dropout 0.05
```

### Evaluation во время обучения

```bash
# Добавьте в скрипт:
--eval_strategy steps \
--eval_steps 100 \
--eval_dataset_use lithology_core%10
```

## Полезные команды

```bash
# Проверить использование GPU
nvidia-smi -l 1

# Убить процесс обучения
pkill -f train_qwen.py

# Посмотреть размер чекпоинта
du -sh output_lithology/checkpoint-*

# Конвертировать чекпоинт для публикации
python qwenvl/tools/merge_lora.py \
    --model_path output_lithology/checkpoint-207 \
    --output_path final_model
```

## Контакты и поддержка

- Репозиторий Qwen3-VL: https://github.com/QwenLM/Qwen3-VL
- Hugging Face: https://huggingface.co/Qwen/Qwen2.5-VL-8B-Instruct
