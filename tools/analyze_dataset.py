#!/usr/bin/env python3
"""
Анализ готового датасета с описаниями от Claude.
"""

import json
from pathlib import Path
from collections import Counter
import re

output_path = Path("dataset/lithology_dataset_claude.jsonl")

if not output_path.exists():
    print("❌ Файл с описаниями Claude ещё не создан")
    exit(1)

# Статистика
records = []
with open(output_path, 'r', encoding='utf-8') as f:
    for line in f:
        records.append(json.loads(line))

print("=" * 80)
print(f"📊 АНАЛИЗ ДАТАСЕТА С ОПИСАНИЯМИ ОТ CLAUDE")
print("=" * 80)

print(f"\n✅ Всего записей: {len(records)}")

# Статистика по скважинам
wells = Counter([r['info']['well'] for r in records])
print(f"\n🔹 Уникальных скважин: {len(wells)}")
print("   Топ-5 скважин по количеству снимков:")
for well, count in wells.most_common(5):
    print(f"   - {well}: {count} снимков")

# Статистика по типам фото
photo_types = Counter([r['info']['photo_type'] for r in records])
print(f"\n📸 Типы фотографий:")
for ptype, count in photo_types.items():
    print(f"   - {ptype}: {count} снимков")

# Статистика длины описаний
expert_lengths = [len(r['answer_expert']) for r in records]
claude_lengths = [len(r['answer_claude']) for r in records]

avg_expert = sum(expert_lengths) / len(expert_lengths)
avg_claude = sum(claude_lengths) / len(claude_lengths)

print(f"\n📝 Длина описаний (символов):")
print(f"   Экспертные описания:")
print(f"   - Средняя: {avg_expert:.0f}")
print(f"   - Минимум: {min(expert_lengths)}")
print(f"   - Максимум: {max(expert_lengths)}")
print(f"\n   Описания Claude:")
print(f"   - Средняя: {avg_claude:.0f}")
print(f"   - Минимум: {min(claude_lengths)}")
print(f"   - Максимум: {max(claude_lengths)}")
print(f"\n   Соотношение: {avg_claude/avg_expert:.2f}x")

# Анализ ключевых терминов в описаниях Claude
print(f"\n🔍 Частые термины в описаниях Claude:")

all_claude_text = ' '.join([r['answer_claude'] for r in records])

# Поиск геологических терминов
rock_types = re.findall(r'(андезит\w*|порфир\w*|габбро|диорит\w*|гранит\w*|туф\w*|метасоматит\w*)',
                        all_claude_text.lower())
rock_counter = Counter(rock_types)

print("\n   Литотипы:")
for term, count in rock_counter.most_common(10):
    print(f"   - {term}: {count}")

# Минералы
minerals = re.findall(r'(пирит\w*|кварц\w*|кальцит\w*|халькопирит\w*|плагиоклаз\w*|эпидот\w*)',
                     all_claude_text.lower())
mineral_counter = Counter(minerals)

print("\n   Минералы:")
for term, count in mineral_counter.most_common(10):
    print(f"   - {term}: {count}")

# Проверка упоминания минерализации
with_mineralization = sum(1 for r in records if 'минерализаци' in r['answer_claude'].lower() and
                         'не наблюдается' not in r['answer_claude'].lower())
without_mineralization = sum(1 for r in records if 'не наблюдается' in r['answer_claude'].lower())

print(f"\n⛏️  Рудная минерализация:")
print(f"   - С минерализацией: {with_mineralization} ({with_mineralization/len(records)*100:.1f}%)")
print(f"   - Без минерализации: {without_mineralization} ({without_mineralization/len(records)*100:.1f}%)")

print("\n" + "=" * 80)
print(f"✅ Датасет готов к использованию!")
print(f"   Файл: {output_path}")
print("=" * 80)
