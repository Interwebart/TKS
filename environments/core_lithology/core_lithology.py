# core_lithology.py
"""
Environment для обучения VLM описанию литологии керна.
"""

import verifiers as vf
from datasets import load_dataset
import base64
import os
import re
from pathlib import Path
from typing import Optional
from PIL import Image
import io

from dotenv import load_dotenv
load_dotenv("/home/dastrix/workspace/tauken/rlvr/.env")


# ============================================
# JUDGE PROMPTS
# ============================================

LITHOLOGY_JUDGE_SYSTEM = """Ты строгий эксперт-геолог месторождения Жосабай, оценивающий качество литологического описания керна.

ВАЖНЫЕ ПРАВИЛА ОЦЕНКИ:
- Сравнивай СТРОГО с эталонным описанием
- Если модель придумала минерализацию, которой нет в эталоне — это грубая ошибка
- Если модель указала неправильный литотип (например, габбро вместо андезитовых порфиритов) — 0 баллов за литотип
- Терминология должна соответствовать эталону"""

LITHOLOGY_JUDGE_PROMPT = """
## МЕТАДАННЫЕ
- Скважина: {well}
- Интервал: {interval_from}-{interval_to}м

## ЭТАЛОННОЕ ОПИСАНИЕ (от геолога):
{answer}

## ОПИСАНИЕ ДЛЯ ОЦЕНКИ:
{response}

## КРИТЕРИИ ОЦЕНКИ

### 1. ЛИТОТИП И ЦВЕТ (0-20 баллов)
- Правильный литотип: андезитовые порфириты, туфы, кора выветривания, метасоматиты, кварцевые жилы
- Если в эталоне "андезитовые порфириты", а в ответе "габбро/диорит" — 0 баллов
- Если в эталоне "кора выветривания", а в ответе "интрузивная порода" — 0 баллов
- Правильный цвет: серый, бурый, зеленоватый, розоватый

### 2. ТЕКСТУРА И СТРУКТУРА (0-20 баллов)
- Текстура: массивная, пятнистая, брекчиевидная
- Структура: порфировая, скрытокристаллическая
- Порфировые выделения: форма, размер, процент от массы

### 3. ВТОРИЧНЫЕ ИЗМЕНЕНИЯ (0-20 баллов)
- Выветривание, окварцевание, калишпатизация, серицитизация
- Прожилки: состав, мощность, количество на 1 п.м., углы к оси керна

### 4. ТРЕЩИНОВАТОСТЬ (0-20 баллов)
- Степень: слабая, средняя, интенсивная
- Количество на 1 п.м. керна
- Углы падения к оси керна

### 5. МИНЕРАЛИЗАЦИЯ И КОНТАКТЫ (0-20 баллов)
- КРИТИЧНО: если в эталоне "минерализации не наблюдается", а модель указала минералы — 0 баллов
- Если минерализация есть — проверь минералы, форму, процент
- Характер контактов

## ФОРМАТ ОТВЕТА
ЛИТОТИП_ЦВЕТ: X/20
ТЕКСТУРА_СТРУКТУРА: X/20
ВТОРИЧНЫЕ_ИЗМЕНЕНИЯ: X/20
ТРЕЩИНОВАТОСТЬ: X/20
МИНЕРАЛИЗАЦИЯ_КОНТАКТЫ: X/20
ИТОГО: X/100
КОММЕНТАРИЙ: кратко основные ошибки
"""


# ============================================
# SYSTEM PROMPT ДЛЯ МОДЕЛИ
# ============================================

LITHOLOGY_SYSTEM_PROMPT = """Ты геолог-литолог месторождения Жосабай (Казахстан). Описывай керн буровых скважин.

## ПРИМЕРЫ ПРАВИЛЬНЫХ ОПИСАНИЙ:

### Пример 1 — Кора выветривания:
"Глинисто-щебнистая кора выветривания по андезитовым порфиритам серовато-бурого, серого цвета. Глины пластичные, жирные на ощупь."

### Пример 2 — Андезитовые порфириты:
"Андезитовые порфириты зеленовато-серого цвета. Породы плотные, крепкие. Текстура массивная, структура порфировая. Порфировые выделения таблитчатой, полуокруглой формы зеленоватого и бледно-розового цвета составляют 25-30% от общей массы. Трещиноватость средняя, на 1 п.м. керна 5-12 трещин с углом падения 15-75° к оси керна. Рудной минерализации визуально не наблюдается."

### Пример 3 — Метасоматиты:
"Хлорит-серицит-кварцевые метасоматиты светло-серого цвета. Породы неоднородные, по трещинам развиваются зеркала скольжения. Рудная минерализация представлена пиритом до 2-3%."

## СТРУКТУРА ОПИСАНИЯ:
1. Тип породы и цвет
2. Текстура и структура, порфировые выделения (форма, размер, % от массы)
3. Вторичные изменения, прожилки (состав, мощность, углы к о.к.)
4. Трещиноватость (количество на 1 п.м., углы к оси керна)
5. Рудная минерализация (если есть) или "визуально не наблюдается"
6. Контакт с нижним интервалом

## ВАЖНО:
- НЕ придумывай минерализацию если её не видно
- Используй терминологию: "к оси керна" (к о.к.), "на 1 п.м."
- Рыхлый материал в верхней части — это кора выветривания, не интрузив
- Плотные столбики керна — андезитовые порфириты"""


# ============================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================

def find_well_directory(well: str, base_dir: str) -> Optional[str]:
    """Находит директорию скважины с учётом префикса номера."""
    base_path = Path(base_dir)
    
    if (base_path / well).exists():
        return str(base_path / well)
    
    for d in base_path.iterdir():
        if d.is_dir() and well in d.name:
            return str(d)
    
    return None


def compress_image(image_path: str, max_size_mb: float = 1.0, max_dimension: int = 1024) -> Optional[bytes]:
    """Сжимает изображение до допустимого размера для VLM."""
    try:
        with Image.open(image_path) as img:
            if img.mode in ('RGBA', 'P'):
                img = img.convert('RGB')
            
            if max(img.size) > max_dimension:
                ratio = max_dimension / max(img.size)
                new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                img = img.resize(new_size, Image.LANCZOS)
            
            quality = 85
            while quality > 20:
                buffer = io.BytesIO()
                img.save(buffer, format='JPEG', quality=quality)
                size_mb = buffer.tell() / (1024 * 1024)
                
                if size_mb <= max_size_mb:
                    return buffer.getvalue()
                
                quality -= 10
            
            return buffer.getvalue()
    except Exception as e:
        print(f"⚠️ Ошибка сжатия: {e}")
        return None


def load_image_as_base64(image_path: str, base_dir: str = "") -> Optional[str]:
    """Загружает и сжимает изображение в base64."""
    if not image_path:
        return None
    
    parts = image_path.split("/")
    if len(parts) < 2:
        return None
    
    well = parts[0]
    rest = "/".join(parts[1:])
    
    well_dir = find_well_directory(well, base_dir)
    if not well_dir:
        return None
    
    full_path = os.path.join(well_dir, rest)
    
    if not os.path.exists(full_path):
        return None
    
    compressed = compress_image(full_path)
    if compressed:
        return base64.standard_b64encode(compressed).decode("utf-8")
    
    return None


def parse_score_from_verdict(verdict: str) -> float:
    """Парсит итоговый балл из ответа judge."""
    match = re.search(r'ИТОГО:\s*(\d+)/100', verdict)
    if match:
        return int(match.group(1)) / 100.0
    
    match = re.search(r'ИТОГО[:\s]*(\d+)', verdict)
    if match:
        score = int(match.group(1))
        if score <= 100:
            return score / 100.0
    
    return 0.0


def parse_subscores_from_verdict(verdict: str) -> dict:
    """Парсит подробные баллы из ответа judge."""
    subscores = {}
    patterns = [
        (r'ЛИТОТИП_ЦВЕТ:\s*(\d+)/20', 'lithotype_score'),
        (r'ТЕКСТУРА_СТРУКТУРА:\s*(\d+)/20', 'texture_score'),
        (r'ВТОРИЧНЫЕ_ИЗМЕНЕНИЯ:\s*(\d+)/20', 'alterations_score'),
        (r'ТРЕЩИНОВАТОСТЬ:\s*(\d+)/20', 'fracturing_score'),
        (r'МИНЕРАЛИЗАЦИЯ_КОНТАКТЫ:\s*(\d+)/20', 'mineralization_score'),
    ]
    
    for pattern, key in patterns:
        match = re.search(pattern, verdict)
        if match:
            subscores[key] = int(match.group(1)) / 20.0
    
    return subscores


# ============================================
# CUSTOM VLM ENVIRONMENT
# ============================================

class VLMLithologyEnv(vf.SingleTurnEnv):
    """SingleTurnEnv с поддержкой multimodal prompt для VLM."""
    
    def __init__(self, images_base_dir: str, **kwargs):
        super().__init__(**kwargs)
        self.images_base_dir = images_base_dir
    
    def _build_multimodal_prompt(self, text_content: str, image_base64: str) -> list:
        """Строит multimodal content для OpenAI-совместимого API."""
        # Убираем [IMAGE_PATH: ...] из текста
        clean_text = re.sub(r'\s*\[IMAGE_PATH:[^\]]+\]', '', text_content).strip()

        return [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
            },
            {"type": "text", "text": clean_text}
        ]

    async def get_prompt_messages(self, state: vf.State) -> vf.Messages:
        """Переопределяем для добавления изображения в prompt."""
        # Получаем базовый prompt от родительского класса
        prompt = await super().get_prompt_messages(state)

        # Получаем image_path из info
        info = state.get("info", {})
        image_path = info.get("image_path", "") if isinstance(info, dict) else ""

        # Загружаем изображение
        image_base64 = load_image_as_base64(image_path, self.images_base_dir)

        # Модифицируем prompt для multimodal
        if image_base64 and isinstance(prompt, list) and len(prompt) > 0:
            new_prompt = []
            for msg in prompt:
                if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    new_prompt.append({
                        "role": "user",
                        "content": self._build_multimodal_prompt(msg["content"], image_base64)
                    })
                else:
                    new_prompt.append(msg)
            return new_prompt

        return prompt


# ============================================
# ENVIRONMENT FACTORY
# ============================================

JUDGE_MODEL = "gpt-4o"  # Используем OpenAI judge (есть API key)

def load_environment(
    data_path: str = "/home/dastrix/workspace/tauken/rlvr/dataset/lithology_dataset.jsonl",
    images_base_dir: str = "/home/dastrix/workspace/tauken/rlvr/dataset/zhsb",
    judge_model: str = JUDGE_MODEL,
    max_samples: int = -1,
    **kwargs
) -> vf.Environment:
    """Загружает VLM environment для литологии керна."""
    
    dataset = load_dataset("json", data_files=data_path, split="train")
    
    if max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    print(f"✅ Загружено {len(dataset)} примеров")
    
    judge_rubric = vf.JudgeRubric(judge_model=judge_model)
    
    async def lithology_vlm_judge(
        completion, answer, info, judge_client, judge_model, state, **kwargs
    ) -> float:
        """VLM Judge для оценки литологии."""
        
        if isinstance(completion, list) and len(completion) > 0:
            response = completion[-1].get("content", "")
        else:
            response = str(completion)
        
        if not response.strip():
            return 0.0
        
        well = info.get("well", "unknown")
        interval_from = info.get("interval_from", 0)
        interval_to = info.get("interval_to", 0)
        image_path = info.get("image_path", "")
        
        image_base64 = load_image_as_base64(image_path, images_base_dir)
        
        judge_user_prompt = LITHOLOGY_JUDGE_PROMPT.format(
            answer=answer,
            response=response,
            well=well,
            interval_from=interval_from,
            interval_to=interval_to,
        )
        
        messages = [{"role": "system", "content": LITHOLOGY_JUDGE_SYSTEM}]
        
        user_content = []
        if image_base64:
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
            })
        
        user_content.append({"type": "text", "text": judge_user_prompt})

        # Используем OpenAI-совместимый формат (работает с Claude через OPENAI_BASE_URL)
        judge_messages = [
            {"role": "system", "content": LITHOLOGY_JUDGE_SYSTEM},
            {"role": "user", "content": user_content}
        ]

        try:
            # Используем OpenAI API (judge_client будет OpenAI client с Anthropic base_url из .env)
            response_obj = await judge_client.chat.completions.create(
                model=judge_model,
                messages=judge_messages,
                max_tokens=800,
                temperature=0.0,
            )

            verdict = response_obj.choices[0].message.content
            state["judge_verdict"] = verdict
            state["judge_subscores"] = parse_subscores_from_verdict(verdict)

            return parse_score_from_verdict(verdict)
            
        except Exception as e:
            print(f"⚠️ Judge error: {e}")
            state["judge_error"] = str(e)
            return 0.0
    
    judge_rubric.add_reward_func(lithology_vlm_judge, weight=1.0)
    
    async def response_length(completion, **kwargs) -> float:
        if isinstance(completion, list) and len(completion) > 0:
            return float(len(completion[-1].get("content", "")))
        return float(len(str(completion)))
    
    judge_rubric.add_metric(response_length)
    
    env = VLMLithologyEnv(
        images_base_dir=images_base_dir,
        dataset=dataset,
        rubric=judge_rubric,
        system_prompt=LITHOLOGY_SYSTEM_PROMPT,
        **kwargs
    )
    
    print(f"✅ VLM Environment создан (judge: {judge_model})")
    return env


# ============================================
# ТЕСТ
# ============================================

if __name__ == "__main__":
    env = load_environment(max_samples=5)
    print(f"Dataset size: {len(env.dataset)}")