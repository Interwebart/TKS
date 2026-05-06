#!/usr/bin/env python3
"""
Скрипт для проверки прогресса генерации описаний от Claude.
"""

import json
from pathlib import Path
from datetime import datetime, timedelta

# Пути
dataset_path = Path("dataset/lithology_dataset.jsonl")
output_path = Path("dataset/lithology_dataset_claude.jsonl")

# Считаем записи
with open(dataset_path, 'r') as f:
    total_records = sum(1 for _ in f)

if output_path.exists():
    with open(output_path, 'r') as f:
        completed_records = sum(1 for _ in f)
else:
    completed_records = 0

remaining = total_records - completed_records
percentage = (completed_records / total_records) * 100

print(f"📊 Статус генерации описаний от Claude")
print(f"=" * 50)
print(f"Всего записей:     {total_records}")
print(f"Обработано:        {completed_records}")
print(f"Осталось:          {remaining}")
print(f"Прогресс:          {percentage:.1f}%")

if completed_records > 0:
    # Оценка времени (примерно 21 сек на запись с учётом rate limit)
    avg_time_per_record = 21  # секунд
    estimated_seconds = remaining * avg_time_per_record
    estimated_time = timedelta(seconds=estimated_seconds)

    print(f"\n⏱️  Оценка времени:")
    print(f"Среднее время на запись: ~{avg_time_per_record} сек")
    print(f"Осталось примерно:       {estimated_time}")

    # Покажем пример последнего описания
    with open(output_path, 'r') as f:
        lines = f.readlines()
        if lines:
            last_record = json.loads(lines[-1])
            print(f"\n📝 Последняя обработанная запись:")
            print(f"Скважина: {last_record['info']['well']}")
            print(f"Интервал: {last_record['info']['interval_from']}-{last_record['info']['interval_to']}м")
            print(f"Фото: {last_record['info']['photo_type']}")
            print(f"\n🤖 Начало описания от Claude:")
            print(last_record['answer_claude'][:300] + "...")
