#!/usr/bin/env python3
"""
Скрипт для сравнения описаний эксперта и Claude.
"""

import json
from pathlib import Path
import sys

output_path = Path("dataset/lithology_dataset_claude.jsonl")

if not output_path.exists():
    print("❌ Файл с описаниями Claude ещё не создан")
    sys.exit(1)

# Читаем первую запись
with open(output_path, 'r', encoding='utf-8') as f:
    record = json.loads(f.readline())

print("=" * 80)
print(f"СРАВНЕНИЕ ОПИСАНИЙ")
print("=" * 80)
print(f"\n📍 Скважина: {record['info']['well']}")
print(f"📏 Интервал: {record['info']['interval_from']}-{record['info']['interval_to']}м")
print(f"📸 Фото: {record['info']['photo_type']}")
print("\n" + "=" * 80)

print("\n👨‍🔬 ЭКСПЕРТНОЕ ОПИСАНИЕ (геолог):")
print("-" * 80)
print(record['answer_expert'])

print("\n" + "=" * 80)
print("\n🤖 ОПИСАНИЕ ОТ CLAUDE SONNET 4:")
print("-" * 80)
print(record['answer_claude'])

print("\n" + "=" * 80)
print("\n📊 СТАТИСТИКА:")
expert_len = len(record['answer_expert'])
claude_len = len(record['answer_claude'])
print(f"Длина экспертного описания: {expert_len} символов")
print(f"Длина описания Claude:      {claude_len} символов")
print(f"Соотношение:                 {claude_len/expert_len:.1f}x")
