---
language:
- ru
tags:
- vision
- geology
- core-sample
- lithology
- mining
- qwen3-vl
license: apache-2.0
datasets:
- RISEF/zhosabay-lithology-cores
pipeline_tag: image-to-text
---

# Qwen3-VL-8B для литологического описания керна месторождения Жосабай

## Описание модели

Это файн-тюненная версия [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), специализированная для генерации детальных литологических описаний керна буровых скважин месторождения **Жосабай** (Казахстан) на русском языке.

Модель обучена на **1664 фотографиях** керна из 28 скважин с экспертными геологическими описаниями.

### Основные характеристики

- **Базовая модель**: Qwen3-VL-8B-Instruct
- **Язык**: Русский
- **Задача**: Vision-to-Text (Image-to-Text)
- **Домен**: Геология, литологическое описание керна
- **Месторождение**: Жосабай, Казахстан
- **Размер**: 8B параметров
- **Размер модели**: ~17GB

### Обученные компоненты

- ✅ **Vision-Language Merger** (обучен)
- ✅ **LLM (все 36 слоев)** (обучен)
- ❌ **Vision Encoder** (заморожен)

## Метрики обучения

| Метрика | Значение |
|---------|----------|
| Loss (начальный) | 1.4244 |
| Loss (финальный) | 0.0272 |
| Снижение loss | 98.1% |
| Эпохи | 3 |
| Время обучения | 37 минут 45 секунд |
| Датасет | 1664 примера |
| Скважины | 28 |
| Шаги обучения | 156 |
| Checkpoint | checkpoint-156 |

### Динамика обучения

```
Эпоха 1: 1.4244 → 0.1067   (↓ 92.5%)
Эпоха 2: 0.1067 → 0.0437   (↓ 59.0%)
Эпоха 3: 0.0437 → 0.0272   (↓ 37.8%)
```

## Использование

### Установка зависимостей

```bash
pip install transformers torch pillow
```

### Пример использования

```python
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

# Загрузка модели
model_id = "RISEF/qwen3-8b-core-tauken"
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",  # Важно!
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

# Подготовка изображения
image = Image.open("path/to/core_sample.jpg")

# Формирование промпта
messages = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "text", "text": "Опиши литологию керна на данном снимке. Скважина: ZHS_025, интервал: 100.0-105.5м."}
    ]
}]

# Генерация описания
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

result = processor.batch_decode(output, skip_special_tokens=True)[0]

# Извлечение ответа модели
if "assistant" in result:
    result = result.split("assistant")[-1].strip()

print(result)
```

### Пример вывода

**Промпт**: "Опиши литологию керна на данном снимке. Скважина: ZHS_001, интервал: 58.5-66.3м."

**Ответ модели**:
```
Андезитовые порфириты зеленовато-серого цвета с порфировой структурой.
Основная масса мелкозернистая, серовато-зеленая. Порфировые выделения
представлены плагиоклазом (до 30%, размером 2-5 мм) и роговой обманкой
(до 15%, размером 1-3 мм).

Вторичные изменения: пропилитизация умеренная, проявлена хлоритизацией и
эпидотизацией. Трещиноватость: 3-4 трещины на 1 погонный метр под углом
30-45° к оси керна.

Прожилки кварц-карбонатного состава мощностью 1-3 мм под углом 60-70° к
оси керна. Рудная минерализация представлена рассеянной вкрапленностью
пирита (1-2%).
```

## Детали обучения

### Конфигурация

- **GPU**: 3x NVIDIA RTX 5090 (32GB каждая)
- **DeepSpeed**: ZeRO-3 с CPU offloading
- **Batch size**: 1 per GPU
- **Gradient accumulation**: 8 steps
- **Effective batch size**: 24
- **Learning rate**: 1e-5
- **Optimizer**: AdamW
- **Precision**: bfloat16
- **Max sequence length**: 4096

### Гиперпараметры

```python
{
  "learning_rate": 1e-5,
  "epochs": 3,
  "batch_size_per_device": 1,
  "gradient_accumulation_steps": 8,
  "warmup_ratio": 0.03,
  "lr_scheduler_type": "cosine",
  "weight_decay": 0.01,
  "max_grad_norm": 1.0,
  "max_pixels": 50176,
  "min_pixels": 784
}
```

## Структура датасета

### Формат данных

```json
{
  "image": "/absolute/path/to/core_photo.JPG",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\\nОпиши литологию керна. Скважина: ZHS_001, интервал: 58.5-66.3м."
    },
    {
      "from": "gpt",
      "value": "Андезитовые порфириты зеленовато-серого цвета..."
    }
  ]
}
```

### Статистика датасета

- **Всего записей**: 1664
- **Уникальных скважин**: 28
- **Типы фото**: wet (585), dry (583), cut (496)
- **Средняя длина описания**: ~1154 символа
- **Язык описаний**: Русский

## Ограничения и предостережения

- Модель обучена **только на месторождении Жосабай** и может не обобщаться на другие месторождения
- Модель генерирует описания в стиле **экспертных описаний Жосабая**
- Не следует использовать для принятия критических решений без проверки специалистом
- Модель может галлюцинировать детали, отсутствующие на фотографии

## Цитирование

Если вы используете эту модель, пожалуйста, укажите:

```bibtex
@misc{qwen3-8b-core-tauken,
  title={Qwen3-VL-8B для литологического описания керна месторождения Жосабай},
  author={RISEF},
  year={2026},
  publisher={HuggingFace},
  url={https://huggingface.co/RISEF/qwen3-8b-core-tauken}
}
```

## Лицензия

Apache 2.0

## Контакты

- **Организация**: RISEF
- **Репозиторий**: [github.com/RISEF/tauken](https://github.com/RISEF/tauken) (если применимо)

## Благодарности

- Alibaba Cloud Qwen Team за базовую модель [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- Эксперты-геологи за детальные описания керна месторождения Жосабай
