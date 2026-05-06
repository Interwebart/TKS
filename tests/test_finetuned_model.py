#!/usr/bin/env python3
"""
Тестирование файн-тюненной модели Qwen3-VL-8B на датасете литологии
Сравнение результатов с экспертными описаниями
"""

import json
import torch
from pathlib import Path
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from tqdm import tqdm
import random

def load_model(model_path):
    """Загрузка обученной модели"""
    print(f"📦 Загрузка модели из {model_path}...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor

def generate_description(model, processor, image_path, well, interval_from, interval_to):
    """Генерация описания для одной фотографии"""
    try:
        image = Image.open(image_path).convert("RGB")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"Опиши литологию керна на данном снимке. Скважина: {well}, интервал: {interval_from}-{interval_to}м."}
            ]
        }]

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

        result = processor.decode(output[0], skip_special_tokens=True)

        # Извлекаем только ответ модели (после промпта)
        if "assistant" in result:
            result = result.split("assistant")[-1].strip()

        return result
    except Exception as e:
        print(f"❌ Ошибка при обработке {image_path}: {e}")
        return None

def main():
    # Пути
    model_path = "/home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-210"
    dataset_path = "/home/dastrix/workspace/tauken/rlvr/dataset/lithology_qwen_format.json"
    output_path = "/home/dastrix/workspace/tauken/rlvr/test_results_100.json"

    # Загрузка датасета
    print("📂 Загрузка датасета...")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    # Выбираем случайные 100 примеров
    random.seed(42)
    test_samples = random.sample(dataset, min(100, len(dataset)))

    print(f"🎲 Выбрано {len(test_samples)} примеров для тестирования")

    # Загрузка модели
    model, processor = load_model(model_path)

    # Тестирование
    results = []
    print(f"\n🧪 Начинаем тестирование на {len(test_samples)} примерах...")

    for idx, sample in enumerate(tqdm(test_samples, desc="Testing")):
        image_path = sample['image']
        conversations = sample['conversations']

        # Извлекаем информацию из промпта
        user_msg = conversations[0]['value']
        expert_answer = conversations[1]['value']

        # Парсим скважину и интервал из промпта
        try:
            parts = user_msg.split("Скважина: ")[1].split(", интервал: ")
            well = parts[0]
            interval_str = parts[1].replace("м.", "")
            interval_from, interval_to = interval_str.split("-")
        except:
            print(f"⚠️  Не удалось распарсить промпт: {user_msg}")
            continue

        # Генерируем описание
        model_answer = generate_description(
            model, processor, image_path, well,
            interval_from, interval_to
        )

        if model_answer:
            results.append({
                "sample_id": idx,
                "image": image_path,
                "well": well,
                "interval": f"{interval_from}-{interval_to}",
                "expert_description": expert_answer,
                "model_description": model_answer
            })

    # Сохранение результатов
    print(f"\n💾 Сохранение результатов в {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Тестирование завершено!")
    print(f"📊 Обработано примеров: {len(results)}/{len(test_samples)}")
    print(f"📄 Результаты сохранены: {output_path}")

    # Выводим несколько примеров
    print("\n" + "="*80)
    print("📝 Примеры результатов (первые 3):")
    print("="*80)

    for i, result in enumerate(results[:3]):
        print(f"\n🔍 Пример {i+1}:")
        print(f"Скважина: {result['well']}, Интервал: {result['interval']}")
        print(f"Изображение: {Path(result['image']).name}")
        print(f"\n👨‍🔬 Эксперт:")
        print(result['expert_description'][:300] + "..." if len(result['expert_description']) > 300 else result['expert_description'])
        print(f"\n🤖 Модель:")
        print(result['model_description'][:300] + "..." if len(result['model_description']) > 300 else result['model_description'])
        print("-" * 80)

if __name__ == "__main__":
    main()
