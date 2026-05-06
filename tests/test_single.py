#!/usr/bin/env python3
"""
Тест одного примера - как в обучении
"""

import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

MODEL_PATH = "./Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-156"

# Пример из датасета
IMAGE_PATH = "dataset/zhsb/ZHS_025_25/photo/cut/66.6-73.8.JPG"
WELL = "ZHS_025_25"
INTERVAL = "66.6-73.8"

print("🚀 Загрузка модели...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map={"": 0}
)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
print("✅ Модель загружена\n")

# Загрузка изображения
image = Image.open(IMAGE_PATH)
print(f"📸 Изображение: {IMAGE_PATH}")
print(f"📍 Скважина: {WELL}, интервал: {INTERVAL}м\n")

# ТОЧНЫЙ промпт как в обучении
prompt = f"Опиши литологию керна на данном снимке. Скважина: {WELL}, интервал: {INTERVAL}м."

messages = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "text", "text": prompt}
    ]
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

print("🔮 Генерация описания...")
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

result = processor.batch_decode(output, skip_special_tokens=True)[0]

# Извлечение ответа
if "assistant" in result:
    result = result.split("assistant")[-1].strip()

print("\n" + "="*80)
print("📝 ОПИСАНИЕ МОДЕЛИ:")
print("="*80)
print(result)
print("="*80)

# Экспертное описание из датасета
EXPERT = """В интервале 66.6-73.8м: Андезитовые порфириты серого цвета, участками с красноватым оттенком. Структура порфировая, текстура массивная. Порфировые выделения состовляют около 55% от общей массы породы, и встречаются в виде мелких округлых форм. Вторичные изменения представлены в виде калишпатизации. Порода сильно трещиноватая, участками разрушена до щебнистого обломочного состаяния, трещины направлены под углом от 10-90° к оси керна, по стенкам трещин отмечаются: глинистый материал трения, корочки и налеты кальцита. По интервалу наблюдаются редкие прожилки кальцитового состава мощностью до 3мм, направлены под разными углами. Минерализация выражена по трещинам и по массе породы в виде вкрапленности пирита. Контак постепенный."""

print("\n📚 ЭКСПЕРТНОЕ ОПИСАНИЕ (из датасета):")
print("="*80)
print(EXPERT)
print("="*80)
