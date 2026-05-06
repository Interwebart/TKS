#!/usr/bin/env python3
"""
Загрузка файн-тюненной модели Qwen3-VL-8B на HuggingFace Hub
"""

from huggingface_hub import HfApi, create_repo
import os
from pathlib import Path

# Параметры
model_path = "/home/dastrix/workspace/tauken/rlvr/Qwen3-VL/qwen-vl-finetune/output_lithology_qwen3/checkpoint-156"
repo_id = "RISEF/qwen3-8b-core-tauken"
readme_path = "/home/dastrix/workspace/tauken/rlvr/MODEL_CARD.md"  # Using MODEL_CARD.md as README for HF

print("🚀 Загрузка модели на HuggingFace Hub")
print(f"📂 Локальная модель: {model_path}")
print(f"🌐 Репозиторий HF: {repo_id}")

# Инициализация API
api = HfApi()

# Создание ПУБЛИЧНОГО репозитория (чтобы избежать лимитов на приватные репозитории)
try:
    print(f"\n📦 Создание публичного репозитория {repo_id}...")
    create_repo(repo_id, exist_ok=True, repo_type="model", private=False)
    print("✅ Репозиторий готов (публичный)")
except Exception as e:
    print(f"⚠️  Репозиторий уже существует или ошибка: {e}")

# Загрузка README (MODEL_CARD.md → README.md)
print(f"\n📄 Загрузка README (MODEL_CARD.md)...")
try:
    api.upload_file(
        path_or_fileobj=readme_path,
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    print("✅ README загружен (MODEL_CARD.md → README.md)")
except Exception as e:
    print(f"❌ Ошибка загрузки README: {e}")

# Загрузка модели (все файлы из checkpoint-210)
print(f"\n📦 Загрузка файлов модели...")
try:
    api.upload_folder(
        folder_path=model_path,
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["*.bin"],  # Игнорируем старые .bin файлы, оставляем только .safetensors
    )
    print("✅ Модель загружена!")
except Exception as e:
    print(f"❌ Ошибка загрузки модели: {e}")
    raise

print(f"\n✅ Готово! Модель доступна: https://huggingface.co/{repo_id}")
