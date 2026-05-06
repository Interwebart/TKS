#!/usr/bin/env python3
"""Быстрый тест модели на ОДНОМ примере"""

import json
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

model_path = "./Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-156"

print("📦 Загрузка модели...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",  # ВРЕМЕННО: flash-attn несовместим с PyTorch 2.11 nightly
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)

# Загрузим первый пример из датасета
with open('dataset/lithology_qwen_format.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

example = data[0]
image_path = example['image']
expert_answer = example['conversations'][1]['value']

# Извлечем промпт
user_prompt = example['conversations'][0]['value']
print(f"\n📄 Промпт из датасета:")
print(repr(user_prompt))

# Загрузим изображение
image = Image.open(image_path).convert("RGB")

# Генерация (точно как в датасете)
messages = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "text", "text": user_prompt}
    ]
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

print("\n🤖 Генерация ответа...")
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

result = processor.batch_decode(output, skip_special_tokens=True)[0]

# Извлекаем только ответ модели
if "assistant\n" in result:
    result = result.split("assistant\n")[-1].strip()
elif "assistant" in result:
    result = result.split("assistant")[-1].strip()

print("\n" + "="*80)
print("👨‍🔬 ЭКСПЕРТ:")
print("="*80)
print(expert_answer[:500] + "..." if len(expert_answer) > 500 else expert_answer)

print("\n" + "="*80)
print("🤖 МОДЕЛЬ:")
print("="*80)
print(result[:500] + "..." if len(result) > 500 else result)

# Проверка на андезит
if "андезит" in result.lower() or "порфирит" in result.lower():
    print("\n✅ УСПЕХ! Модель упомянула андезиты/порфириты!")
else:
    print("\n❌ ОШИБКА! Модель не распознала андезитовые порфириты")
