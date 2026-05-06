#!/usr/bin/env python3
"""
Скрипт для генерации литологических описаний от Claude для всех снимков в датасете.
Результат сохраняется в lithology_dataset_claude.jsonl
"""

import json
import base64
import os
from pathlib import Path
from PIL import Image
import io
from anthropic import Anthropic
from tqdm import tqdm
import time

# Загружаем API ключ
from dotenv import load_dotenv
load_dotenv()

# Системный промпт для Claude (как эксперт-геолог)
LITHOLOGY_SYSTEM_PROMPT = """Ты опытный геолог-разведчик месторождения Жосабай (Казахстан).
Твоя задача — составить детальное литологическое описание керна по фотографии.

СТРУКТУРА ОПИСАНИЯ:
1. Литотип и цвет (например: "Андезитовые порфириты зеленовато-серого цвета")
2. Текстура и структура (массивная, порфировая, гнейсовая и т.д.)
3. Основная масса и порфировые выделения (состав, размер, форма, процент)
4. Вторичные изменения (окварцевание, калишпатизация, серицитизация, эпидотизация)
5. Трещиноватость (степень, количество трещин на 1 п.м., углы к оси керна)
6. Прожилки и жилы (состав, мощность, углы падения)
7. Рудная минерализация (если видна: пирит, халькопирит, борнит и т.д.)
8. Контакты (характер контакта с соседними интервалами)

ВАЖНЫЕ ТРЕБОВАНИЯ:
- Используй строгую геологическую терминологию
- НЕ придумывай минерализацию, если её не видно на снимке
- Указывай углы падения трещин и прожилков относительно оси керна (в градусах)
- Описывай крепость породы (плотная, ослабленная, рыхлая)
- Если керн разрушен — опиши степень дробления (щебень, дресва)
- Если видны разные интервалы на одном снимке — описывай последовательно сверху вниз

ПРИМЕРЫ ФОРМУЛИРОВОК:
- "Андезитовые порфириты темно-серого цвета. Текстура массивная, структура порфировая."
- "Порфировые выделения плагиоклаза таблитчатой формы, размером 2-5мм, составляют 30-35% от общей массы."
- "Трещиноватость средней степени, на 1 п.м. керна 5-8 трещин с углом падения 45-75° к оси керна."
- "Кварц-кальцитовые прожилки мощностью 0.5-2см секут керн под углом 35-60° к оси."
- "Рудная минерализация представлена тонкой вкрапленностью пирита (до 1%), одиночные кубики размером 1-2мм."
- "Рудной минерализации визуально не наблюдается."
"""


def compress_image(image_path: str, max_size_mb: float = 0.95, max_dimension: int = 1024) -> bytes:
    """Сжатие изображения для отправки в API (как в core_lithology.py)"""
    with Image.open(image_path) as img:
        # Конвертируем в RGB если нужно
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')

        # Resize если слишком большое
        if max(img.size) > max_dimension:
            ratio = max_dimension / max(img.size)
            new_size = tuple(int(dim * ratio) for dim in img.size)
            img = img.resize(new_size, Image.Resampling.LANCZOS)

        # Сжимаем JPEG с итеративным подбором качества
        quality = 85
        while quality > 20:
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=quality, optimize=True)
            size_mb = buffer.tell() / (1024 * 1024)

            if size_mb <= max_size_mb:
                return buffer.getvalue()

            quality -= 5

        # Если не удалось сжать до нужного размера
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=20, optimize=True)
        return buffer.getvalue()


def find_well_directory(base_path: Path, well_name: str) -> Path:
    """Находит директорию скважины (с или без числового префикса)"""
    # Попробуем найти напрямую
    if (base_path / well_name).exists():
        return base_path / well_name

    # Поищем с числовым префиксом
    for dir_path in base_path.iterdir():
        if dir_path.is_dir() and well_name in dir_path.name:
            return dir_path

    raise FileNotFoundError(f"Well directory not found for {well_name}")


def generate_description(client: Anthropic, image_path: str, well: str, interval_from: float, interval_to: float) -> str:
    """Генерирует описание литологии от Claude для одного снимка"""

    # Сжимаем и кодируем изображение
    image_bytes = compress_image(image_path)
    image_base64 = base64.b64encode(image_bytes).decode('utf-8')

    # Формируем промпт
    user_prompt = f"""Опиши литологию керна на данном снимке.

Скважина: {well}
Интервал: {interval_from}-{interval_to}м

Дай детальное профессиональное описание, как опытный геолог."""

    # Вызываем Claude API
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        system=LITHOLOGY_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": image_base64,
                        },
                    },
                    {
                        "type": "text",
                        "text": user_prompt,
                    }
                ],
            }
        ],
    )

    return message.content[0].text


def main():
    # Инициализация
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not found in environment")

    client = Anthropic(api_key=api_key)

    # Пути
    dataset_path = Path("/home/dastrix/workspace/tauken/rlvr/dataset/lithology_dataset.jsonl")
    zhsb_base_path = Path("/home/dastrix/workspace/tauken/rlvr/dataset/zhsb")
    output_path = Path("/home/dastrix/workspace/tauken/rlvr/dataset/lithology_dataset_claude.jsonl")

    # Загружаем существующий датасет
    print(f"Загружаем датасет из {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = [json.loads(line) for line in f]

    print(f"Всего записей: {len(dataset)}")

    # Проверяем, есть ли уже обработанные записи
    processed_images = set()
    if output_path.exists():
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                processed_images.add(record['info']['image_path'])
        print(f"Найдено уже обработанных записей: {len(processed_images)}")

    # Обрабатываем каждую запись
    success_count = 0
    error_count = 0

    with open(output_path, 'a', encoding='utf-8') as out_f:
        for record in tqdm(dataset, desc="Генерация описаний от Claude"):
            info = record['info']
            image_rel_path = info['image_path']

            # Пропускаем уже обработанные
            if image_rel_path in processed_images:
                continue

            try:
                # Находим путь к изображению
                well_dir = find_well_directory(zhsb_base_path, info['well'])
                image_path = well_dir / "photo" / info['photo_type'] / Path(image_rel_path).name

                if not image_path.exists():
                    print(f"\n⚠️  Изображение не найдено: {image_path}")
                    error_count += 1
                    continue

                # Генерируем описание
                claude_description = generate_description(
                    client=client,
                    image_path=str(image_path),
                    well=info['well'],
                    interval_from=info['interval_from'],
                    interval_to=info['interval_to']
                )

                # Формируем новую запись
                new_record = {
                    "prompt": record['prompt'],
                    "answer_expert": record['answer'],  # Оригинальное экспертное описание
                    "answer_claude": claude_description,  # Описание от Claude
                    "info": info
                }

                # Сохраняем
                out_f.write(json.dumps(new_record, ensure_ascii=False) + '\n')
                out_f.flush()

                success_count += 1

                # Rate limiting (примерно 10 запросов в минуту для Tier 1)
                time.sleep(6.5)

            except Exception as e:
                print(f"\n❌ Ошибка при обработке {image_rel_path}: {e}")
                error_count += 1
                continue

    print(f"\n✅ Готово!")
    print(f"   Успешно обработано: {success_count}")
    print(f"   Ошибок: {error_count}")
    print(f"   Результат сохранён в: {output_path}")


if __name__ == "__main__":
    main()
