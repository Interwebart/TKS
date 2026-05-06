"""
CoreLithology v2 FastAPI Backend
MinIO integration + YOLO + Qwen OCR + API lithology
"""

import logging
import sys
import base64
import os
from io import BytesIO
from pathlib import Path
from typing import Optional
import json
import re
from collections import Counter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Add project root to path for minio_client
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import minio_client

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx
import asyncio
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import anthropic

# Load API key from .env
ENV_PATH = PROJECT_ROOT / ".env"
if ENV_PATH.exists():
    with open(ENV_PATH) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, _, value = line.strip().partition("=")
                os.environ[key] = value

# Initialize API client
api_client = anthropic.Anthropic()
logger.info("API client initialized")

# === Load Models ===
YOLO_PATH = PROJECT_ROOT / "models" / "kern_yolo_seg" / "best.pt"
QWEN_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

logger.info("Loading YOLO segmentation...")
yolo_model = YOLO(str(YOLO_PATH))
logger.info("YOLO segmentation loaded!")

# Rock classification (35 classes)
ROCK_CLS_PATH = PROJECT_ROOT / "runs" / "classify" / "rock_35_class" / "weights" / "best.pt"
if ROCK_CLS_PATH.exists():
    logger.info(f"Loading Rock Classifier: {ROCK_CLS_PATH}")
    rock_classifier = YOLO(str(ROCK_CLS_PATH))
    logger.info(f"Rock Classifier loaded! {len(rock_classifier.names)} classes")
else:
    rock_classifier = None
    logger.info("Rock Classifier NOT FOUND - classification disabled")

logger.info("Loading Qwen3-VL...")
qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
    QWEN_MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa"
)
qwen_processor = AutoProcessor.from_pretrained(QWEN_MODEL_ID)
logger.info("Qwen3-VL loaded!")

# === Supabase Auth ===
SUPABASE_URL = "https://tkhlaxubhjlpxnhjakef.supabase.co"
SUPABASE_SERVICE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InRraGxheHViaGpscHhuaGpha2VmIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc3NDM2MTI2OCwiZXhwIjoyMDg5OTM3MjY4fQ.2vFKkc9OTKIEo3-vhadIjjhQ76UPxa-mJGcx4PSdnok"

security = HTTPBearer(auto_error=False)

async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify Supabase JWT token and return user info."""
    if not credentials:
        raise HTTPException(status_code=401, detail="Not authenticated")

    token = credentials.credentials
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{SUPABASE_URL}/auth/v1/user",
            headers={
                "Authorization": f"Bearer {token}",
                "apikey": SUPABASE_SERVICE_KEY,
            }
        )

    if resp.status_code != 200:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    return resp.json()


# === FastAPI App ===
app = FastAPI(title="CoreLithology v3 API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# === Helper Functions ===
def crop_to_base64(crop_array, rotate_vertical=False):
    """Convert numpy crop to base64 JPEG."""
    img = Image.fromarray(crop_array).convert("RGB")
    if rotate_vertical and img.width > img.height:
        img = img.rotate(90, expand=True)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def pil_to_base64(img_pil):
    """Convert PIL image to base64 JPEG."""
    buffer = BytesIO()
    img_pil.convert("RGB").save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def run_vlm(image_pil, prompt, max_tokens=512):
    """Run local VLM inference (Qwen)."""
    messages = [{"role": "user", "content": [{"type": "image", "image": image_pil}, {"type": "text", "text": prompt}]}]
    inputs = qwen_processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(qwen_model.device)
    inputs.pop("token_type_ids", None)
    input_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        generated_ids = qwen_model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return qwen_processor.decode(generated_ids[0][input_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)


ROCK_NAMES_RU = {
    # DCID-512-35 model classes (with numeric prefixes)
    "1.red sandstone": "Красный песчаник",
    "2.light sandstone": "Светлый песчаник",
    "3.gray-green sandstone": "Серо-зелёный песчаник",
    "4.gray siltstone": "Серый алевролит",
    "5.brown siltstone": "Бурый алевролит",
    "6.carbonaceous siltstone": "Углистый алевролит",
    "7.mudstone": "Аргиллит",
    "8.granite": "Гранит",
    "9.megacrystic granite": "Мегакристаллический гранит",
    "10.monzogranite": "Монцогранит",
    "11.fine-grained granite": "Мелкозернистый гранит",
    "12.pegmatite": "Пегматит",
    "13.basalt": "Базальт",
    "14.fine-grained basalt": "Мелкозернистый базальт",
    "15.gabbro": "Габбро",
    "16.dolerite": "Долерит",
    "17.white marble": "Белый мрамор",
    "18.blue marble": "Голубой мрамор",
    "19.dolomite": "Доломит",
    "20.black shale": "Чёрный сланец",
    "21.red shale": "Красный сланец",
    "22.dark green calc-silicate": "Тёмно-зелёный кальцсиликат",
    "23.brown calc-silicate": "Бурый кальцсиликат",
    "24.skarn": "Скарн",
    "25.red-brown dacite": "Красно-бурый дацит",
    "26.black dacite": "Чёрный дацит",
    "27.rhyolite": "Риолит",
    "28.banded iron formation": "Полосчатая железорудная формация",
    "29.hematite breccia": "Гематитовая брекчия",
    "30.altered breccia": "Изменённая брекчия",
    "31.schist": "Сланец (шист)",
    "32.gneiss": "Гнейс",
    "33.porphyry": "Порфир",
    "34.brecciated mudstone": "Брекчированный аргиллит",
    "35.shale fragments": "Обломки сланца",
}


def translate_rock_name(name):
    # Try exact lowercase match first (DCID classes have spaces/dots)
    name_lower = name.lower()
    if name_lower in ROCK_NAMES_RU:
        return ROCK_NAMES_RU[name_lower]
    # Fallback: normalize underscores
    name_lower = name_lower.replace(" ", "_").replace("-", "_")
    return ROCK_NAMES_RU.get(name_lower, name)


def classify_rock(crop):
    if rock_classifier is None:
        return {"rock_type": "-", "confidence": 0, "top5": []}
    img_pil = Image.fromarray(crop).convert("RGB")
    img_resized = img_pil.resize((512, 512))
    results = rock_classifier.predict(source=np.array(img_resized), verbose=False)
    result = results[0]
    if result.probs is not None:
        top1_idx = result.probs.top1
        top1_conf = float(result.probs.top1conf)
        top5_indices = result.probs.top5
        top5_confs = result.probs.top5conf.tolist()
        class_name = rock_classifier.names[top1_idx]
        class_name_ru = translate_rock_name(class_name)
        top5 = []
        for idx, conf in zip(top5_indices, top5_confs):
            orig_name = rock_classifier.names[idx]
            top5.append({"class": translate_rock_name(orig_name), "class_en": orig_name, "confidence": round(conf * 100, 1)})
        return {"rock_type": class_name_ru, "rock_type_en": class_name, "confidence": round(top1_conf * 100, 1), "top5": top5}
    return {"rock_type": "неизвестно", "confidence": 0, "top5": []}


def segment_cores(image, confidence=0.25):
    """YOLO segmentation."""
    results = yolo_model.predict(source=image, imgsz=1024, conf=confidence, verbose=False)
    result = results[0]
    annotated = result.plot()[:, :, ::-1]
    cores = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        for i, (box, cls, conf) in enumerate(zip(boxes, classes, confs)):
            if int(cls) == 0:
                x1, y1, x2, y2 = map(int, box)
                crop = image[y1:y2, x1:x2]
                cores.append({"id": i, "bbox": [x1, y1, x2, y2], "y_center": (y1 + y2) / 2, "confidence": float(conf), "crop": crop})
    cores.sort(key=lambda c: c["y_center"])
    for idx, c in enumerate(cores):
        c["order"] = idx + 1
    return annotated, cores


def extract_tray_info(image_pil):
    """OCR tags - site, well, date, depths (Qwen)."""
    prompt = """Это фото лотка с геологическим керном. Прочитай ВСЕ бирки на лотке.

Найди и извлеки:
- Участок/месторождение (например: "Жосабай", "ZHSB")
- Номер скважины (например: "СКВ-123", "DDH-45")
- Глубину ОТ и ДО в метрах (например: "120.0 - 127.8 м")
- Дату (если есть)

Верни JSON:
{
  "site": "название участка",
  "well": "номер скважины",
  "depth_from": число (метры),
  "depth_to": число (метры),
  "date": "дата или null"
}

ВАЖНО: depth_from и depth_to должны быть числами, не строками!
Только JSON, без пояснений."""

    response = run_vlm(image_pil, prompt, max_tokens=512)
    try:
        match = re.search(r'\{[\s\S]*\}', response)
        if match:
            data = json.loads(match.group())
            if isinstance(data.get("depth_from"), str):
                data["depth_from"] = float(data["depth_from"].replace(",", "."))
            if isinstance(data.get("depth_to"), str):
                data["depth_to"] = float(data["depth_to"].replace(",", "."))
            return data
    except:
        pass
    return {}


OBSERVATION_PROMPT = """Проанализируй этот фрагмент бурового керна. Опиши ТОЛЬКО то, что видишь визуально.
НЕ интерпретируй литологию и тип породы. Просто опиши наблюдения.

Верни JSON со следующими полями:
{
  "цвет": "основной цвет керна",
  "доп_цвета": ["список других видимых цветов"],
  "зернистость": "мелкая/средняя/крупная/переменная",
  "структура": ["массивная", "слоистая", "полосчатая", "брекчированная", и т.д.],
  "трещиноватость": "нет/слабая/умеренная/сильная/интенсивная",
  "углы_трещин": ["горизонтальные", "вертикальные", "под углом ~45°", и т.д.],
  "прожилки": [{"цвет": "белый/серый/и т.д.", "толщина_мм": "1-3", "частота": "редкие/умеренно/много"}],
  "окисление": "нет/локальные бурые пятна/повсеместное/и т.д.",
  "поверхность": "свежая/выветрелая/полированная/шероховатая",
  "включения": [{"цвет": "...", "размер_мм": "...", "форма": "..."}],
  "примечания": "другие видимые особенности: каверны, брекчирование, контакты и т.д."
}

Выведи ТОЛЬКО валидный JSON, без пояснений."""


def describe_core_observation(crop):
    """Describe single core crop via Qwen."""
    crop_pil = Image.fromarray(crop).convert("RGB")
    response = run_vlm(crop_pil, OBSERVATION_PROMPT, max_tokens=600)
    try:
        match = re.search(r'\{[\s\S]*\}', response)
        if match:
            return json.loads(match.group())
    except:
        pass
    return {"raw_response": response}


LITHOLOGY_PROMPT = """Ты эксперт-геолог. Проанализируй фото бурового керна (сухой{wet_note}).
Интервал: {interval_from}-{interval_to} м, длина рейса: {run_length} м.

## Визуальные наблюдения (Qwen VLM):
{observations}

## Заполни ВСЕ поля строго по методике ТКС:

1. **Порода** — тип породы (андезит, базальт, диорит, габбро, гранит, и т.д.)
2. **Цвет породы** — основной цвет (серый, тёмно-серый, зеленовато-серый, и т.д.)
3. **Структура** — выбери из: Афанитовая, Стекловатая, Миндалекаменная, Порфировая, Слабопорфировидная, Обломочная, Гранобластическая, Порфиробластическая
4. **Размер зерна** — выбери: очень тонкозернистая (<0.1мм), мелкозернистая (0.1-1мм), среднезернистая (1-5мм), крупнозернистая (>5мм)
5. **Текстура** — выбери из: массивная, слоистая, полосчатая, брекчиевидная, флюидальная, прожилковая, сетчатая
6. **Вторичные изменения** — выбери из: нет, серицитизация, хлоритизация, силицификация, карбонатизация, эпидотизация, лимонитизация, глинизация. Или "нет"
7. **Прожилкование** — опиши видимые прожилки (состав, толщина, частота) или "Не наблюдается"
8. **Минерализация** (ВАЖНО: это НЕ петрографический состав, а РУДНЫЕ минералы — сульфиды, оксиды):
   - наличие: Не наблюдается / Единичные признаки / Редкая / Умеренная / Интенсивная
   - тип: Вкрапленная / Прожилковая / Прожилково-вкрапленная / Гнездовая / Массивная / "-"
   - распределение: Равномерная / Неравномерная / Локальная / Приурочена к трещинам / "-"
   - интенсивность_процент: число 0-100
9. **Трещиноватость** — слабая / умеренная / сильная / очень сильная
10. **SCR** — оцени суммарную длину цельных кусков керна ≥3-4см в данном рейсе (в МЕТРАХ)
11. **RQD** — оцени суммарную длину цельных кусков керна >10см в данном рейсе (в МЕТРАХ)
12. **Трещины по углам** — подсчитай количество видимых трещин:
    - 0-30° (пологие, субгоризонтальные)
    - 30-60° (средний угол)
    - 60-90° (крутые, субвертикальные)
13. **Описание** — связное описание интервала целиком (порода, цвет, структура, текстура, изменения, прожилки, минерализация)

## JSON (строго этот формат):
{{
  "порода": "тип породы",
  "цвет": "цвет породы",
  "структура": "тип структуры",
  "размер_зерна": "категория",
  "текстура": "тип текстуры",
  "вторичные_изменения": "тип или нет",
  "прожилкование": "описание или Не наблюдается",
  "минерализация": {{
    "наличие": "категория",
    "тип": "форма или -",
    "распределение": "категория или -",
    "интенсивность_процент": 0
  }},
  "трещиноватость": "категория",
  "scr_м": число,
  "rqd_м": число,
  "трещины_0_30": число,
  "трещины_30_60": число,
  "трещины_60_90": число,
  "описание": "связное описание интервала"
}}

ВАЖНО: SCR и RQD в МЕТРАХ (не процентах). Минерализация — только рудные минералы (сульфиды/оксиды), НЕ петрографический состав. Если минерализации нет — "Визуально не наблюдается".
Отвечай ТОЛЬКО валидным JSON."""


def analyze_tray_lithology(dry_image_np, wet_image_np, obs, interval_from, interval_to):
    """Analyze single core via API with paired dry+wet crop images."""
    obs_text = f"""- Цвет: {obs.get('цвет', '-')}
- Доп. цвета: {', '.join(obs.get('доп_цвета', [])) if isinstance(obs.get('доп_цвета'), list) else obs.get('доп_цвета', '-')}
- Зернистость: {obs.get('зернистость', '-')}
- Структура: {', '.join(obs.get('структура', [])) if isinstance(obs.get('структура'), list) else obs.get('структура', '-')}
- Трещиноватость: {obs.get('трещиноватость', '-')}
- Углы трещин: {', '.join(obs.get('углы_трещин', [])) if isinstance(obs.get('углы_трещин'), list) else obs.get('углы_трещин', '-')}
- Прожилки: {obs.get('прожилки', '-')}
- Окисление: {obs.get('окисление', '-')}
- Поверхность: {obs.get('поверхность', '-')}
- Включения: {obs.get('включения', '-')}
- Примечания: {obs.get('примечания', '-')}"""

    run_length = round(interval_to - interval_from, 2)
    has_wet = wet_image_np is not None
    wet_note = " + мокрый" if has_wet else ""

    prompt = LITHOLOGY_PROMPT.format(
        observations=obs_text,
        interval_from=interval_from,
        interval_to=interval_to,
        run_length=run_length,
        wet_note=wet_note,
    )

    dry_b64 = crop_to_base64(dry_image_np)
    content = [
        {"type": "text", "text": "Фото СУХОГО керна:"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": dry_b64}},
    ]
    if has_wet:
        wet_b64 = crop_to_base64(wet_image_np)
        content.append({"type": "text", "text": "Фото МОКРОГО керна (лучше видна минерализация и цвет):"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": wet_b64}})
    content.append({"type": "text", "text": prompt})

    try:
        response = api_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{"role": "user", "content": content}]
        )
        result_text = response.content[0].text
        match = re.search(r'\{[\s\S]*\}', result_text)
        if match:
            return json.loads(match.group())
    except Exception as e:
        logger.error(f"API error: {e}")
    return {"error": "Failed to parse response"}


def generate_tray_description(litho_results, depth_from, depth_to):
    """Generate a single coherent description for the entire tray interval via API.

    Per TKS methodology: description covers the full interval (from tag to tag),
    not individual core segments.
    """
    if not litho_results:
        return "-"

    # Collect per-core data into a summary text
    core_summaries = []
    for i, litho in enumerate(litho_results, 1):
        if litho.get("error"):
            continue
        parts = []
        if litho.get("порода"):
            parts.append(f"порода: {litho['порода']}")
        if litho.get("цвет"):
            parts.append(f"цвет: {litho['цвет']}")
        if litho.get("структура"):
            parts.append(f"структура: {litho['структура']}")
        if litho.get("текстура"):
            parts.append(f"текстура: {litho['текстура']}")
        if litho.get("вторичные_изменения") and litho["вторичные_изменения"] != "нет":
            parts.append(f"вторичные изменения: {litho['вторичные_изменения']}")
        if litho.get("прожилкование") and litho["прожилкование"] != "Не наблюдается":
            parts.append(f"прожилкование: {litho['прожилкование']}")
        miner = litho.get("минерализация", {})
        if isinstance(miner, dict) and miner.get("наличие") and miner["наличие"] not in ("Не наблюдается", "Визуально не наблюдается"):
            parts.append(f"минерализация: {miner['наличие']}")
        if litho.get("трещиноватость"):
            parts.append(f"трещиноватость: {litho['трещиноватость']}")
        if parts:
            core_summaries.append(f"Керн {i}: {'; '.join(parts)}")

    if not core_summaries:
        return "-"

    cores_text = "\n".join(core_summaries)
    run_length = round(depth_to - depth_from, 2)

    prompt = f"""Ты эксперт-геолог. На основе данных по отдельным кернам составь ОДНО связное описание всего интервала {depth_from}-{depth_to} м (длина рейса {run_length} м).

Данные по кернам:
{cores_text}

Требования по методике ТКС:
- Описание формируется на весь интервал (от бирки до бирки), НЕ по отдельным кернам
- Стиль: геологический, лаконичный, профессиональный
- Укажи: преобладающую породу, цвет, структуру, текстуру, вторичные изменения (если есть), прожилкование (если есть), минерализацию (только рудную, если есть), общую трещиноватость
- Если порода однородна по всему интервалу — опиши как единый литотип
- Если есть контакты/смена пород — укажи на какой глубине
- 2-4 предложения, на русском языке

Отвечай ТОЛЬКО текстом описания, без кавычек и заголовков."""

    try:
        response = api_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )
        desc = response.content[0].text.strip()
        logger.info(f"Generated tray description: {desc[:80]}...")
        return desc
    except Exception as e:
        logger.error(f"Failed to generate tray description: {e}")
        # Fallback: concatenate individual descriptions
        descs = [l.get("описание", "") for l in litho_results if l.get("описание")]
        return descs[0] if descs else "-"


def calculate_summary(litho_results, depth_from=0, depth_to=0):
    """Calculate summary from all cores (24-column template format)."""
    if not litho_results:
        return {}
    rock_types, rqd_values, scr_values = [], [], []
    fractures_0_30, fractures_30_60, fractures_60_90 = [], [], []
    for litho in litho_results:
        if litho.get("порода"):
            rock_types.append(litho["порода"])
        rqd_val = litho.get("rqd_м")
        if rqd_val is not None and isinstance(rqd_val, (int, float)):
            rqd_values.append(rqd_val)
        scr_val = litho.get("scr_м")
        if scr_val is not None and isinstance(scr_val, (int, float)):
            scr_values.append(scr_val)
        for key, lst in [("трещины_0_30", fractures_0_30), ("трещины_30_60", fractures_30_60), ("трещины_60_90", fractures_60_90)]:
            val = litho.get(key)
            if val is not None and isinstance(val, (int, float)):
                lst.append(val)
    predominant_rock = Counter(rock_types).most_common(1)[0][0] if rock_types else "-"
    total_rqd = round(sum(rqd_values), 2) if rqd_values else 0
    total_scr = round(sum(scr_values), 2) if scr_values else 0
    total_frac = sum(sum(lst) for lst in [fractures_0_30, fractures_30_60, fractures_60_90])

    # Generate unified description for the entire interval
    logger.info("Generating unified tray description...")
    unified_description = generate_tray_description(litho_results, depth_from, depth_to)

    return {
        "predominant_rock": predominant_rock,
        "total_rqd_m": total_rqd,
        "total_scr_m": total_scr,
        "total_fractures": int(total_frac),
        "fractures_0_30": int(sum(fractures_0_30)),
        "fractures_30_60": int(sum(fractures_30_60)),
        "fractures_60_90": int(sum(fractures_60_90)),
        "description": unified_description,
    }


# === State ===
current_state = {
    "image": None,           # dry numpy array
    "image_pil": None,       # dry PIL Image
    "cores": None,           # dry YOLO results
    "wet_image": None,       # wet numpy array
    "wet_cores": None,       # wet YOLO results
    "paired_cores": None,    # list of {dry_crop, wet_crop, order, bbox}
    "well": None,
    "tray_info": None,       # current tray metadata
}
current_analysis = {"cores_data": None, "summary": None, "tray": None}


# ==================== MinIO ENDPOINTS ====================

@app.get("/")
async def root():
    return {"status": "ok", "service": "CoreLithology v2 API", "storage": "MinIO"}


@app.get("/wells")
async def get_wells(user=Depends(get_current_user)):
    """List all wells in MinIO."""
    try:
        wells = minio_client.list_wells()
        result = []
        for w in wells:
            dry_count = len(minio_client.list_photos(w, "dry"))
            wet_count = len(minio_client.list_photos(w, "wet"))
            result.append({"name": w, "dry_count": dry_count, "wet_count": wet_count})
        return {"wells": result}
    except Exception as e:
        logger.error(f"MinIO error: {e}")
        raise HTTPException(status_code=500, detail=f"MinIO error: {str(e)}")


@app.get("/wells/{well}/trays")
async def get_trays(well: str, user=Depends(get_current_user)):
    """List all tray pairs (dry+wet) for a well."""
    try:
        pairs = minio_client.match_dry_wet(well)
        trays = []
        for i, p in enumerate(pairs):
            trays.append({
                "index": i,
                "dry_file": p["dry_file"],
                "wet_file": p["wet_file"],
                "interval_from": p["interval_from"],
                "interval_to": p["interval_to"],
                "has_wet": p["wet_file"] is not None,
            })
        return {"well": well, "total": len(trays), "trays": trays}
    except Exception as e:
        logger.error(f"MinIO error: {e}")
        raise HTTPException(status_code=500, detail=f"MinIO error: {str(e)}")


@app.get("/wells/{well}/trays/{index}/preview")
async def get_tray_preview(well: str, index: int, photo_type: str = "dry", user=Depends(get_current_user)):
    """Get tray photo as base64 preview."""
    try:
        pairs = minio_client.match_dry_wet(well)
        if index < 0 or index >= len(pairs):
            raise HTTPException(status_code=404, detail=f"Tray index {index} not found")

        pair = pairs[index]
        filename = pair["dry_file"] if photo_type == "dry" else pair.get("wet_file")
        if not filename:
            raise HTTPException(status_code=404, detail=f"No {photo_type} photo for this tray")

        img = minio_client.get_photo(well, filename, photo_type)
        # Resize for preview
        max_dim = 1200
        if max(img.size) > max_dim:
            ratio = max_dim / max(img.size)
            img = img.resize((int(img.width * ratio), int(img.height * ratio)))

        b64 = pil_to_base64(img)
        return {
            "image": b64,
            "filename": filename,
            "interval_from": pair["interval_from"],
            "interval_to": pair["interval_to"],
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Preview error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _load_and_prep_image(well, filename, photo_type):
    """Load image from MinIO, apply EXIF, resize to max 2000px."""
    from PIL import ImageOps
    img_pil = minio_client.get_photo(well, filename, photo_type)
    img_pil = ImageOps.exif_transpose(img_pil)
    image = np.array(img_pil.convert("RGB"))
    h, w = image.shape[:2]
    if max(h, w) > 2000:
        scale = 2000 / max(h, w)
        image = np.array(Image.fromarray(image).resize((int(w * scale), int(h * scale))))
    return image


def _annotate_image(image, cores):
    """Draw YOLO boxes and labels on image."""
    import cv2
    annotated = image.copy()
    for core in cores:
        x1, y1, x2, y2 = core["bbox"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(annotated, f"#{core['order']}", (x1+5, y1+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return annotated


def _pair_cores(dry_cores, wet_cores):
    """Pair dry and wet crops by order (sorted by Y position).

    Returns list of dicts with dry_crop, wet_crop (or None), order, bbox.
    """
    n = max(len(dry_cores), len(wet_cores))
    paired = []
    for i in range(n):
        dry = dry_cores[i] if i < len(dry_cores) else None
        wet = wet_cores[i] if i < len(wet_cores) else None
        paired.append({
            "order": i + 1,
            "dry_crop": dry["crop"] if dry else None,
            "wet_crop": wet["crop"] if wet else None,
            "bbox": dry["bbox"] if dry else wet["bbox"],
            "dry_bbox": dry["bbox"] if dry else None,
            "wet_bbox": wet["bbox"] if wet else None,
        })
    return paired


@app.post("/wells/{well}/trays/{index}/ocr")
async def run_minio_ocr(well: str, index: int, confidence: float = 0.25, user=Depends(get_current_user)):
    """Step 1: Load from MinIO + YOLO segmentation of BOTH dry+wet + OCR."""
    logger.info(f"=== MinIO OCR: {well} tray #{index} ===")

    try:
        pairs = minio_client.match_dry_wet(well)
        if index < 0 or index >= len(pairs):
            raise HTTPException(status_code=404, detail=f"Tray index {index} not found")

        pair = pairs[index]

        # Load and segment DRY image
        logger.info(f"Loading DRY: {well}/dry/{pair['dry_file']}")
        dry_image = _load_and_prep_image(well, pair["dry_file"], "dry")
        logger.info("YOLO segmentation DRY...")
        _, dry_cores = segment_cores(dry_image, confidence)
        logger.info(f"DRY: found {len(dry_cores)} cores")

        # Load and segment WET image
        wet_image = None
        wet_cores = []
        wet_annotated_b64 = None
        if pair.get("wet_file"):
            logger.info(f"Loading WET: {well}/wet/{pair['wet_file']}")
            wet_image = _load_and_prep_image(well, pair["wet_file"], "wet")
            logger.info("YOLO segmentation WET...")
            _, wet_cores = segment_cores(wet_image, confidence)
            logger.info(f"WET: found {len(wet_cores)} cores")
            wet_annotated = _annotate_image(wet_image, wet_cores)
            wet_annotated_b64 = crop_to_base64(wet_annotated, rotate_vertical=False)

        # Pair cores by order
        paired = _pair_cores(dry_cores, wet_cores)
        logger.info(f"Paired: {len(paired)} cores (dry={len(dry_cores)}, wet={len(wet_cores)})")
        if len(dry_cores) != len(wet_cores) and wet_cores:
            logger.warning(f"Core count mismatch! dry={len(dry_cores)}, wet={len(wet_cores)}")

        # Store state
        current_state["image"] = dry_image
        current_state["image_pil"] = Image.fromarray(dry_image)
        current_state["wet_image"] = wet_image
        current_state["cores"] = dry_cores
        current_state["wet_cores"] = wet_cores
        current_state["paired_cores"] = paired
        current_state["well"] = well
        current_state["tray_info"] = pair

        # Annotated dry image
        dry_annotated = _annotate_image(dry_image, dry_cores)
        dry_annotated_b64 = crop_to_base64(dry_annotated, rotate_vertical=False)

        # OCR from dry image
        logger.info("OCR...")
        tray_ocr = extract_tray_info(Image.fromarray(dry_image).convert("RGB"))
        logger.info(f"OCR done: {tray_ocr}")

        return {
            "annotated_image": dry_annotated_b64,
            "wet_annotated_image": wet_annotated_b64,
            "ocr": tray_ocr,
            "num_cores": len(paired),
            "num_dry_cores": len(dry_cores),
            "num_wet_cores": len(wet_cores),
            "tray": {
                "dry_file": pair["dry_file"],
                "wet_file": pair["wet_file"],
                "interval_from": pair["interval_from"],
                "interval_to": pair["interval_to"],
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"OCR error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/wells/{well}/trays/{index}/analyze")
async def run_minio_analysis(
    well: str, index: int,
    depth_from: float = 0, depth_to: float = 0,
    num_trays: int = 8, tray_number: int = 1,
    max_cores: int = 10, confidence: float = 0.25,
    user=Depends(get_current_user)
):
    """Step 2: Qwen observations + API lithology using paired dry+wet crops."""
    logger.info(f"=== MinIO ANALYSIS: {well} tray #{index} ===")

    if current_state["image"] is None:
        raise HTTPException(status_code=400, detail="No image loaded. Run OCR first.")

    paired = current_state.get("paired_cores")
    if not paired:
        # Fallback: re-segment if no paired cores
        logger.info("No paired cores, re-running segmentation...")
        dry_image = current_state["image"]
        _, dry_cores = segment_cores(dry_image, confidence)
        wet_image = current_state.get("wet_image")
        wet_cores = []
        if wet_image is not None:
            _, wet_cores = segment_cores(wet_image, confidence)
        paired = _pair_cores(dry_cores, wet_cores)
        current_state["paired_cores"] = paired

    num_cores_found = len(paired)
    if num_cores_found == 0:
        raise HTTPException(status_code=400, detail="Cores not found. Try lowering YOLO Confidence.")

    # Calculate depths
    tray_info = current_state.get("tray_info", {})
    tray_depth_from = tray_info.get("interval_from", 0)
    tray_depth_to = tray_info.get("interval_to", 0)
    depth_per_tray = tray_depth_to - tray_depth_from
    depth_per_core = depth_per_tray / num_cores_found if num_cores_found > 0 and depth_per_tray > 0 else 0

    logger.info(f"Tray: {tray_depth_from:.2f}-{tray_depth_to:.2f}m, {num_cores_found} paired cores")

    cores_data = []
    for i, pc in enumerate(paired[:int(max_cores)]):
        logger.info(f"Processing paired core {i+1}/{min(num_cores_found, int(max_cores))}...")

        dry_crop = pc["dry_crop"]
        wet_crop = pc["wet_crop"]

        # Use dry crop for classification and observations; fallback to wet if no dry
        obs_crop = dry_crop if dry_crop is not None else wet_crop
        rock_class = classify_rock(obs_crop)
        obs = describe_core_observation(obs_crop)

        core_depth_from = tray_depth_from + i * depth_per_core
        core_depth_to = core_depth_from + depth_per_core

        has_wet = wet_crop is not None
        logger.info(f"  API analysis core {i+1} (dry{'+ wet' if has_wet else ' only'})...")
        litho = analyze_tray_lithology(
            dry_crop, wet_crop,
            obs, core_depth_from, core_depth_to
        )

        # Build base64 images for frontend
        dry_b64 = crop_to_base64(dry_crop, rotate_vertical=True) if dry_crop is not None else None
        wet_b64 = crop_to_base64(wet_crop, rotate_vertical=True) if wet_crop is not None else None

        cores_data.append({
            "number": i + 1,
            "depth_from": round(core_depth_from, 2),
            "depth_to": round(core_depth_to, 2),
            "bbox": pc["bbox"],
            "image_base64": dry_b64,
            "wet_image_base64": wet_b64,
            "rock_classification": rock_class,
            "observations": obs,
            "lithology": litho
        })

    litho_results = [c["lithology"] for c in cores_data]
    summary = calculate_summary(litho_results, tray_depth_from, tray_depth_to)

    tray_data = {
        "number": tray_number,
        "total": num_trays,
        "depth_from": round(tray_depth_from, 2),
        "depth_to": round(tray_depth_to, 2)
    }
    current_analysis["cores_data"] = cores_data
    current_analysis["summary"] = summary
    current_analysis["tray"] = tray_data

    logger.info("=== ANALYSIS DONE ===")

    return {"tray": tray_data, "summary": summary, "cores": cores_data}


# ==================== SSE STREAMING ANALYSIS ====================

@app.post("/wells/{well}/trays/{index}/analyze-stream")
async def run_minio_analysis_stream(
    well: str, index: int,
    depth_from: float = 0, depth_to: float = 0,
    num_trays: int = 8, tray_number: int = 1,
    max_cores: int = 10, confidence: float = 0.25,
    user=Depends(get_current_user)
):
    """Step 2 with SSE: streams pipeline progress events."""
    logger.info(f"=== SSE ANALYSIS: {well} tray #{index} ===")

    if current_state["image"] is None:
        raise HTTPException(status_code=400, detail="No image loaded. Run OCR first.")

    paired = current_state.get("paired_cores")
    if not paired:
        dry_image = current_state["image"]
        _, dry_cores = segment_cores(dry_image, confidence)
        wet_image = current_state.get("wet_image")
        wet_cores = []
        if wet_image is not None:
            _, wet_cores = segment_cores(wet_image, confidence)
        paired = _pair_cores(dry_cores, wet_cores)
        current_state["paired_cores"] = paired

    num_cores_found = len(paired)
    if num_cores_found == 0:
        raise HTTPException(status_code=400, detail="Cores not found.")

    tray_info = current_state.get("tray_info", {})
    tray_depth_from = tray_info.get("interval_from", 0)
    tray_depth_to = tray_info.get("interval_to", 0)
    depth_per_tray = tray_depth_to - tray_depth_from
    depth_per_core = depth_per_tray / num_cores_found if num_cores_found > 0 and depth_per_tray > 0 else 0

    total_cores = min(num_cores_found, int(max_cores))

    async def event_stream():
        import json as _json

        def sse(event, data):
            return f"event: {event}\ndata: {_json.dumps(data, ensure_ascii=False)}\n\n"

        # Send pipeline init
        yield sse("init", {"total_cores": total_cores, "depth_from": tray_depth_from, "depth_to": tray_depth_to})

        cores_data = []

        for i, pc in enumerate(paired[:total_cores]):
            core_num = i + 1
            dry_crop = pc["dry_crop"]
            wet_crop = pc["wet_crop"]
            obs_crop = dry_crop if dry_crop is not None else wet_crop

            core_depth_from = tray_depth_from + i * depth_per_core
            core_depth_to = core_depth_from + depth_per_core

            # --- YOLO classification ---
            yield sse("stage", {"core": core_num, "total": total_cores, "model": "yolo", "status": "running", "label": "YOLO классификация"})
            await asyncio.sleep(0)  # yield control

            rock_class = classify_rock(obs_crop)

            yield sse("stage", {"core": core_num, "total": total_cores, "model": "yolo", "status": "done", "label": "YOLO классификация"})

            # --- Qwen observation ---
            yield sse("stage", {"core": core_num, "total": total_cores, "model": "qwen", "status": "running", "label": "Qwen3-VL наблюдение"})
            await asyncio.sleep(0)

            obs = describe_core_observation(obs_crop)

            yield sse("stage", {"core": core_num, "total": total_cores, "model": "qwen", "status": "done", "label": "Qwen3-VL наблюдение"})

            # --- Claude lithology ---
            has_wet = wet_crop is not None
            yield sse("stage", {"core": core_num, "total": total_cores, "model": "claude", "status": "running", "label": "Gemma3 27B литология"})
            await asyncio.sleep(0)

            litho = analyze_tray_lithology(dry_crop, wet_crop, obs, core_depth_from, core_depth_to)

            yield sse("stage", {"core": core_num, "total": total_cores, "model": "claude", "status": "done", "label": "Gemma3 27B литология"})

            # Build base64 images
            dry_b64 = crop_to_base64(dry_crop, rotate_vertical=True) if dry_crop is not None else None
            wet_b64 = crop_to_base64(wet_crop, rotate_vertical=True) if wet_crop is not None else None

            core_data = {
                "number": core_num,
                "depth_from": round(core_depth_from, 2),
                "depth_to": round(core_depth_to, 2),
                "bbox": pc["bbox"],
                "image_base64": dry_b64,
                "wet_image_base64": wet_b64,
                "rock_classification": rock_class,
                "observations": obs,
                "lithology": litho
            }
            cores_data.append(core_data)

            # Send completed core
            yield sse("core_done", {"core": core_data})

        # --- Summary ---
        yield sse("stage", {"core": 0, "total": total_cores, "model": "claude", "status": "running", "label": "Gemma3 27B сводка по интервалу"})
        await asyncio.sleep(0)

        litho_results = [c["lithology"] for c in cores_data]
        summary = calculate_summary(litho_results, tray_depth_from, tray_depth_to)

        yield sse("stage", {"core": 0, "total": total_cores, "model": "claude", "status": "done", "label": "Gemma3 27B сводка по интервалу"})

        tray_data = {
            "number": tray_number,
            "total": num_trays,
            "depth_from": round(tray_depth_from, 2),
            "depth_to": round(tray_depth_to, 2)
        }
        current_analysis["cores_data"] = cores_data
        current_analysis["summary"] = summary
        current_analysis["tray"] = tray_data

        # Final result
        yield sse("complete", {"tray": tray_data, "summary": summary, "cores": cores_data})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ==================== LEGACY UPLOAD ENDPOINT ====================

@app.post("/ocr")
async def run_ocr_upload(file: UploadFile = File(...), confidence: float = 0.25, user=Depends(get_current_user)):
    """Legacy: upload file + YOLO + OCR."""
    logger.info("=== LEGACY OCR ENDPOINT ===")

    contents = await file.read()
    from PIL import ImageOps
    img_pil = Image.open(BytesIO(contents))
    img_pil = ImageOps.exif_transpose(img_pil)
    image = np.array(img_pil.convert("RGB"))

    h, w = image.shape[:2]
    if max(h, w) > 2000:
        scale = 2000 / max(h, w)
        image = np.array(Image.fromarray(image).resize((int(w * scale), int(h * scale))))

    current_state["image"] = image
    current_state["image_pil"] = Image.fromarray(image)
    current_state["cores"] = None

    _, cores = segment_cores(image, confidence)
    current_state["cores"] = cores

    import cv2
    annotated = image.copy()
    for core in cores:
        x1, y1, x2, y2 = core["bbox"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(annotated, f"#{core['order']}", (x1+5, y1+25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    tray_info = extract_tray_info(Image.fromarray(image).convert("RGB"))
    annotated_b64 = crop_to_base64(annotated, rotate_vertical=False)

    return {"annotated_image": annotated_b64, "ocr": tray_info, "num_cores": len(cores)}


@app.post("/analyze")
async def run_analysis_legacy(
    depth_from: float, depth_to: float,
    num_trays: int = 8, tray_number: int = 1,
    max_cores: int = 10, confidence: float = 0.25,
    user=Depends(get_current_user)
):
    """Legacy analyze endpoint."""
    if current_state["image"] is None:
        raise HTTPException(status_code=400, detail="No image. Run /ocr first.")

    image = current_state["image"]
    cores = current_state["cores"]
    if cores is None or len(cores) == 0:
        _, cores = segment_cores(image, confidence)
    if len(cores) == 0:
        raise HTTPException(status_code=400, detail="No cores found.")

    num_cores = len(cores)
    total_interval = depth_to - depth_from
    depth_per_tray = total_interval / num_trays if num_trays > 0 else 0
    tray_depth_from = depth_from + (tray_number - 1) * depth_per_tray
    tray_depth_to = tray_depth_from + depth_per_tray
    depth_per_core = depth_per_tray / num_cores if num_cores > 0 and depth_per_tray > 0 else 0

    cores_data = []
    for i, core in enumerate(cores[:int(max_cores)]):
        rock_class = classify_rock(core["crop"])
        obs = describe_core_observation(core["crop"])
        core_depth_from = tray_depth_from + i * depth_per_core
        core_depth_to = core_depth_from + depth_per_core
        litho = analyze_tray_lithology(core["crop"], None, obs, core_depth_from, core_depth_to)
        cores_data.append({
            "number": i + 1, "depth_from": round(core_depth_from, 2), "depth_to": round(core_depth_to, 2),
            "bbox": core["bbox"], "image_base64": crop_to_base64(core["crop"], rotate_vertical=True),
            "rock_classification": rock_class, "observations": obs, "lithology": litho
        })

    summary = calculate_summary([c["lithology"] for c in cores_data])
    tray_data = {"number": tray_number, "total": num_trays, "depth_from": round(tray_depth_from, 2), "depth_to": round(tray_depth_to, 2)}
    current_analysis["cores_data"] = cores_data
    current_analysis["summary"] = summary
    current_analysis["tray"] = tray_data

    return {"tray": tray_data, "summary": summary, "cores": cores_data}


@app.post("/export")
async def export_report(
    depth_from: float = 0, depth_to: float = 0,
    num_trays: int = 8, tray_number: int = 1,
    well: str = "", site: str = "",
    user=Depends(get_current_user)
):
    """Export report to Excel matching the 24-column template (Шаблон.xlsx).

    2-row header with merged cells, 'Минерализация' spanning S1:V1.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
    from openpyxl.utils import get_column_letter
    from fastapi.responses import StreamingResponse

    if current_analysis["cores_data"] is None:
        raise HTTPException(status_code=400, detail="No analysis data.")

    cores_data = current_analysis["cores_data"]
    if len(cores_data) == 0:
        raise HTTPException(status_code=400, detail="No cores")

    tray_info = current_state.get("tray_info", {})
    if not depth_from and not depth_to:
        depth_from = tray_info.get("interval_from", 0)
        depth_to = tray_info.get("interval_to", 0)

    wb = Workbook()
    ws = wb.active
    ws.title = "Литология"

    # === Styles ===
    header_font = Font(name="Calibri", bold=True, size=10)
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    data_align = Alignment(vertical="top", wrap_text=True)
    num_align = Alignment(horizontal="center", vertical="top")
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )
    header_fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")

    # === 24-column headers ===
    # Row 1: main headers (A-R single, S:V merged as "Минерализация", W-X single)
    row1_headers = [
        "Участок", "Скважина", "от, м\n(по биркам)", "до, м\n(по биркам)",
        "длина, м", "выход\nкерна, м", "SCR", "RQD",
        "Кол-во\nтрещин\n0-30°", "Кол-во\nтрещин\n30-60°", "Кол-во\nтрещин\n60-90°",
        "Порода", "Цвет\nпороды", "Структура", "Размер\nзерна", "Текстура",
        "Вторичные\nизменения", "Прожил-\nкование",
        "Минерализация", None, None, None,  # S-V merged in row 1
        "Трещино-\nватость", "Описание",
    ]
    # Row 2: sub-headers (only S-V have sub-headers)
    row2_sub = [
        None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None, None,
        None, None,
        "Наличие\nминера-\nлизации", "Тип\n(форма)", "Распреде-\nление", "Интенсив-\nность, %",
        None, None,
    ]

    # Write row 1
    for col_idx, header in enumerate(row1_headers, 1):
        if header is not None:
            cell = ws.cell(row=1, column=col_idx, value=header)
            cell.font = header_font
            cell.alignment = header_align
            cell.border = thin_border
            cell.fill = header_fill

    # Write row 2 sub-headers
    for col_idx, sub in enumerate(row2_sub, 1):
        cell = ws.cell(row=2, column=col_idx)
        if sub is not None:
            cell.value = sub
        cell.font = header_font
        cell.alignment = header_align
        cell.border = thin_border
        cell.fill = header_fill

    # Merge cells: A1:A2 through R1:R2 (columns without sub-headers)
    for col in range(1, 19):  # A=1 through R=18
        ws.merge_cells(start_row=1, start_column=col, end_row=2, end_column=col)
    # Merge "Минерализация" S1:V1
    ws.merge_cells(start_row=1, start_column=19, end_row=1, end_column=22)
    # Merge W1:W2 and X1:X2
    ws.merge_cells(start_row=1, start_column=23, end_row=2, end_column=23)
    ws.merge_cells(start_row=1, start_column=24, end_row=2, end_column=24)

    # === Common data ===
    site_name = site or tray_info.get("site", "Жосабай")
    well_name = well or current_state.get("well", "-")
    run_length = round(depth_to - depth_from, 2)

    # ================================================================
    # ЛИСТ 1: "Литология" — по строке на каждый керн (детально)
    # ================================================================
    for row_idx, core in enumerate(cores_data, 3):  # data starts at row 3
        litho = core.get("lithology", {})
        miner = litho.get("минерализация", {})
        if not isinstance(miner, dict):
            miner = {"наличие": str(miner)}

        core_length = round(core.get("depth_to", 0) - core.get("depth_from", 0), 2)

        data = [
            site_name,
            well_name,
            core.get("depth_from", 0),
            core.get("depth_to", 0),
            core_length,
            core_length,  # выход керна = длина для одного керна
            litho.get("scr_м", 0) if isinstance(litho.get("scr_м"), (int, float)) else 0,
            litho.get("rqd_м", 0) if isinstance(litho.get("rqd_м"), (int, float)) else 0,
            int(litho.get("трещины_0_30", 0)) if isinstance(litho.get("трещины_0_30"), (int, float)) else 0,
            int(litho.get("трещины_30_60", 0)) if isinstance(litho.get("трещины_30_60"), (int, float)) else 0,
            int(litho.get("трещины_60_90", 0)) if isinstance(litho.get("трещины_60_90"), (int, float)) else 0,
            litho.get("порода", "-"),
            litho.get("цвет", "-"),
            litho.get("структура", "-"),
            litho.get("размер_зерна", "-"),
            litho.get("текстура", "-"),
            litho.get("вторичные_изменения", "-"),
            litho.get("прожилкование", "-"),
            miner.get("наличие", "-"),
            miner.get("тип", "-"),
            miner.get("распределение", "-"),
            miner.get("интенсивность_процент", 0),
            litho.get("трещиноватость", "-"),
            litho.get("описание", "-"),
        ]

        for col_idx, val in enumerate(data, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.border = thin_border
            if col_idx in (3, 4, 5, 6, 7, 8, 9, 10, 11, 22):
                cell.alignment = num_align
                if isinstance(val, (int, float)):
                    cell.number_format = '0.00' if col_idx in (3, 4, 5, 6, 7, 8) else '0'
            else:
                cell.alignment = data_align

        ws.row_dimensions[row_idx].height = 60

    # === Column widths (Sheet 1) ===
    col_widths = {
        1: 12, 2: 14, 3: 10, 4: 10, 5: 10, 6: 10, 7: 8, 8: 8,
        9: 10, 10: 10, 11: 10, 12: 18, 13: 16, 14: 18, 15: 16,
        16: 16, 17: 18, 18: 18, 19: 18, 20: 16, 21: 16, 22: 14,
        23: 14, 24: 60,
    }
    for col, width in col_widths.items():
        ws.column_dimensions[get_column_letter(col)].width = width

    ws.row_dimensions[1].height = 40
    ws.row_dimensions[2].height = 40
    ws.freeze_panes = "A3"

    # ================================================================
    # ЛИСТ 2: "Сводка" — одна строка на весь интервал (от бирки до бирки)
    # ================================================================
    ws2 = wb.create_sheet(title="Сводка")

    # Copy same 24-column header structure
    for col_idx, header in enumerate(row1_headers, 1):
        if header is not None:
            cell = ws2.cell(row=1, column=col_idx, value=header)
            cell.font = header_font
            cell.alignment = header_align
            cell.border = thin_border
            cell.fill = header_fill

    for col_idx, sub in enumerate(row2_sub, 1):
        cell = ws2.cell(row=2, column=col_idx)
        if sub is not None:
            cell.value = sub
        cell.font = header_font
        cell.alignment = header_align
        cell.border = thin_border
        cell.fill = header_fill

    for col in range(1, 19):
        ws2.merge_cells(start_row=1, start_column=col, end_row=2, end_column=col)
    ws2.merge_cells(start_row=1, start_column=19, end_row=1, end_column=22)
    ws2.merge_cells(start_row=1, start_column=23, end_row=2, end_column=23)
    ws2.merge_cells(start_row=1, start_column=24, end_row=2, end_column=24)

    # Aggregate all cores into one summary row
    all_litho = [c.get("lithology", {}) for c in cores_data]

    rock_types = [l.get("порода", "-") for l in all_litho if l.get("порода")]
    predominant_rock = Counter(rock_types).most_common(1)[0][0] if rock_types else "-"
    colors = [l.get("цвет", "-") for l in all_litho if l.get("цвет")]
    predominant_color = Counter(colors).most_common(1)[0][0] if colors else "-"
    structures = [l.get("структура", "-") for l in all_litho if l.get("структура")]
    predominant_structure = Counter(structures).most_common(1)[0][0] if structures else "-"
    grain_sizes = [l.get("размер_зерна", "-") for l in all_litho if l.get("размер_зерна")]
    predominant_grain = Counter(grain_sizes).most_common(1)[0][0] if grain_sizes else "-"
    textures = [l.get("текстура", "-") for l in all_litho if l.get("текстура")]
    predominant_texture = Counter(textures).most_common(1)[0][0] if textures else "-"
    alterations = [l.get("вторичные_изменения", "-") for l in all_litho if l.get("вторичные_изменения") and l["вторичные_изменения"] != "нет"]
    predominant_alt = Counter(alterations).most_common(1)[0][0] if alterations else "нет"
    veinings = [l.get("прожилкование", "-") for l in all_litho if l.get("прожилкование") and l["прожилкование"] != "Не наблюдается"]
    predominant_vein = Counter(veinings).most_common(1)[0][0] if veinings else "Не наблюдается"
    fracturings = [l.get("трещиноватость", "-") for l in all_litho if l.get("трещиноватость")]
    predominant_fract = Counter(fracturings).most_common(1)[0][0] if fracturings else "-"

    total_scr = sum(l.get("scr_м", 0) for l in all_litho if isinstance(l.get("scr_м"), (int, float)))
    total_rqd = sum(l.get("rqd_м", 0) for l in all_litho if isinstance(l.get("rqd_м"), (int, float)))
    total_f030 = sum(l.get("трещины_0_30", 0) for l in all_litho if isinstance(l.get("трещины_0_30"), (int, float)))
    total_f3060 = sum(l.get("трещины_30_60", 0) for l in all_litho if isinstance(l.get("трещины_30_60"), (int, float)))
    total_f6090 = sum(l.get("трещины_60_90", 0) for l in all_litho if isinstance(l.get("трещины_60_90"), (int, float)))

    miner_all = [l.get("минерализация", {}) for l in all_litho]
    miner_all = [m if isinstance(m, dict) else {"наличие": str(m)} for m in miner_all]
    miner_significant = [m for m in miner_all if m.get("наличие") and m["наличие"] not in ("Не наблюдается", "Визуально не наблюдается", "-")]
    if miner_significant:
        best_miner = max(miner_significant, key=lambda m: m.get("интенсивность_процент", 0))
    else:
        best_miner = {"наличие": "Визуально не наблюдается", "тип": "-", "распределение": "-", "интенсивность_процент": 0}

    summary = current_analysis.get("summary", {})
    unified_description = summary.get("description", "-")

    summary_data = [
        site_name, well_name, depth_from, depth_to, run_length,
        round(total_scr + total_rqd, 2) if total_scr or total_rqd else run_length,
        round(total_scr, 2), round(total_rqd, 2),
        int(total_f030), int(total_f3060), int(total_f6090),
        predominant_rock, predominant_color, predominant_structure,
        predominant_grain, predominant_texture, predominant_alt, predominant_vein,
        best_miner.get("наличие", "-"), best_miner.get("тип", "-"),
        best_miner.get("распределение", "-"), best_miner.get("интенсивность_процент", 0),
        predominant_fract, unified_description,
    ]

    for col_idx, val in enumerate(summary_data, 1):
        cell = ws2.cell(row=3, column=col_idx, value=val)
        cell.border = thin_border
        if col_idx in (3, 4, 5, 6, 7, 8, 9, 10, 11, 22):
            cell.alignment = num_align
            if isinstance(val, (int, float)):
                cell.number_format = '0.00' if col_idx in (3, 4, 5, 6, 7, 8) else '0'
        else:
            cell.alignment = data_align

    # Column widths & row heights (Sheet 2)
    for col, width in col_widths.items():
        ws2.column_dimensions[get_column_letter(col)].width = width
    ws2.row_dimensions[1].height = 40
    ws2.row_dimensions[2].height = 40
    ws2.row_dimensions[3].height = 100
    ws2.freeze_panes = "A3"

    output = BytesIO()
    wb.save(output)
    output.seek(0)

    filename = f"lithology_{well_name}_{tray_number}.xlsx"

    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8004)
