#!/usr/bin/env python3
"""
Конвертирует датасет lithology_dataset_claude.jsonl в формат Qwen3-VL для файн-тюнинга.
"""

import json
from pathlib import Path
from tqdm import tqdm

# Пути
input_path = Path("dataset/lithology_dataset_claude.jsonl")
output_path = Path("dataset/lithology_qwen_format.json")
zhsb_base = Path("dataset/zhsb")

def find_well_directory(base_path: Path, well_name: str) -> Path:
    """Находит директорию скважины (с или без числового префикса)"""
    if (base_path / well_name).exists():
        return base_path / well_name

    for dir_path in base_path.iterdir():
        if dir_path.is_dir() and well_name in dir_path.name:
            return dir_path

    raise FileNotFoundError(f"Well directory not found for {well_name}")


def convert_dataset():
    """Конвертирует датасет в формат Qwen3-VL"""

    qwen_data = []

    with open(input_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Конвертация в Qwen формат"):
            record = json.loads(line)
            info = record['info']

            # Находим путь к изображению
            try:
                well_dir = find_well_directory(zhsb_base, info['well'])
                image_rel_path = Path(info['image_path']).name
                image_path = well_dir / "photo" / info['photo_type'] / image_rel_path

                # Проверяем существование
                if not image_path.exists():
                    print(f"⚠️  Пропускаем: {image_path} не найден")
                    continue

                # Абсолютный путь
                image_rel = str(image_path.absolute())

                # Формируем промпт
                user_prompt = f"Опиши литологию керна на данном снимке. Скважина: {info['well']}, интервал: {info['interval_from']}-{info['interval_to']}м."

                # Используем экспертное описание как ground truth
                expert_answer = record['answer_expert']

                # Формат Qwen3-VL
                qwen_record = {
                    "image": image_rel,
                    "conversations": [
                        {
                            "from": "human",
                            "value": f"<image>\n{user_prompt}"
                        },
                        {
                            "from": "gpt",
                            "value": expert_answer
                        }
                    ]
                }

                qwen_data.append(qwen_record)

            except Exception as e:
                print(f"❌ Ошибка при обработке {info['image_path']}: {e}")
                continue

    # Сохраняем
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(qwen_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Готово!")
    print(f"   Конвертировано записей: {len(qwen_data)}")
    print(f"   Сохранено в: {output_path}")

    # Показываем пример
    if qwen_data:
        print(f"\n📝 Пример записи:")
        print(json.dumps(qwen_data[0], ensure_ascii=False, indent=2)[:500] + "...")


if __name__ == "__main__":
    convert_dataset()
