# ✅ Файн-тюнинг Qwen3-VL-8B готов к запуску!

## 🎯 Конфигурация

- **Модель:** Qwen/Qwen3-VL-8B-Instruct (именно Qwen3, не 2.5!)
- **Датасет:** 1664 записи с литологическими описаниями
- **GPU:** 1, 2, 3 (GPU 0 свободна)
- **Формат данных:** Экспертные описания (не Claude)

## 🚀 Запуск обучения

### Вариант 1: Автоматический

```bash
cd /home/dastrix/workspace/tauken/rlvr
./start_qwen_training.sh
```

### Вариант 2: Ручной

```bash
cd /home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate

# Запуск обучения
bash scripts/sft_lithology_8b.sh
```

### Вариант 3: В фоне

```bash
cd /home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate

nohup bash scripts/sft_lithology_8b.sh > ../../training_qwen3.log 2>&1 &

# Мониторинг
tail -f ../../training_qwen3.log
```

## 📊 Параметры обучения

| Параметр | Значение |
|----------|----------|
| Модель | **Qwen3-VL-8B-Instruct** |
| Датасет | lithology_core (1664 записей) |
| Данные | Экспертные описания геологов |
| GPU | 1, 2, 3 |
| Batch size | 2 × 3 × 4 = 24 |
| Learning rate | 1e-5 |
| Epochs | 3 |
| Шагов | ~207 |
| Время | ~3-6 часов |
| Output | `output_lithology_qwen3/` |

## 📁 Структура данных

Датасет использует **экспертные описания** (не Claude):

```json
{
  "image": "/path/to/image.JPG",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\nОпиши литологию керна..."
    },
    {
      "from": "gpt",
      "value": "Андезитовые порфириты..."  // Экспертное описание
    }
  ]
}
```

## ⚠️ Важно про GPU

У вас **RTX 5090** (compute capability sm_120), который частично не поддерживается PyTorch 2.6. Обучение будет работать, но могут быть ограничения по производительности.

## 📈 Мониторинг

### TensorBoard

```bash
cd Qwen3-VL/qwen-vl-finetune
source ../venv_qwen_ft/bin/activate
tensorboard --logdir=./output_lithology_qwen3 --port=6006
```

URL: http://localhost:6006

### Логи и GPU

```bash
# Логи
tail -f training_qwen3.log

# GPU мониторинг
nvidia-smi -l 1

# Процессы
ps aux | grep train_qwen.py
```

## 🎯 Результат

Модель будет сохранена в:
```
Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/
├── checkpoint-200/
└── checkpoint-207/  (финальная)
```

## 🧪 Тестирование после обучения

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import torch

# Загрузка модели
model_path = "Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-207"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0"
)
processor = AutoProcessor.from_pretrained(model_path)

# Тест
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

output = model.generate(**inputs, max_new_tokens=512)
result = processor.decode(output[0], skip_special_tokens=True)
print(result)
```

## ✅ Все готово!

Можно запускать:

```bash
./start_qwen_training.sh
```

Удачи! 🚀
