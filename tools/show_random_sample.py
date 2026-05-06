#!/usr/bin/env python3
"""
Показывает случайную запись из датасета для сравнения описаний.
"""

import json
from pathlib import Path
import random
import sys

output_path = Path("dataset/lithology_dataset_claude.jsonl")

if not output_path.exists():
    print("❌ Файл с описаниями Claude ещё не создан")
    sys.exit(1)

# Читаем все записи
with open(output_path, 'r', encoding='utf-8') as f:
    records = [json.loads(line) for line in f]

if not records:
    print("❌ Датасет пустой")
    sys.exit(1)

# Выбираем случайную запись
record = random.choice(records)

print("\n" + "=" * 80)
print(f"🎲 СЛУЧАЙНЫЙ ПРИМЕР ИЗ ДАТАСЕТА")
print("=" * 80)
print(f"\n📍 Скважина: {record['info']['well']}")
print(f"📏 Интервал: {record['info']['interval_from']}-{record['info']['interval_to']}м")
print(f"📸 Фото: {record['info']['photo_type']}")
print(f"🗂️  Путь: {record['info']['image_path']}")

print("\n" + "=" * 80)
print("👨‍🔬 ЭКСПЕРТНОЕ ОПИСАНИЕ:")
print("-" * 80)
print(record['answer_expert'])

print("\n" + "=" * 80)
print("🤖 ОПИСАНИЕ ОТ CLAUDE:")
print("-" * 80)
print(record['answer_claude'])

print("\n" + "=" * 80)
print(f"📊 Длина: эксперт={len(record['answer_expert'])} | Claude={len(record['answer_claude'])} символов")
print("=" * 80 + "\n")
