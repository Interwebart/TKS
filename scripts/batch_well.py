#!/usr/bin/env python3
"""
Пакетная обработка всех лотков скважины.
Для каждого лотка: YOLO сегм. + YOLO классиф. + Qwen3-VL + API литология → Excel.

Использование:
    CUDA_VISIBLE_DEVICES=3 python scripts/batch_well.py --well ZHS_001_25

Результат: reports/ZHS_001_25/tray_01_0.0-7.5.xlsx, tray_02_7.5-15.2.xlsx, ...
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import minio_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ── Load .env ──
ENV_PATH = PROJECT_ROOT / ".env"
if ENV_PATH.exists():
    with open(ENV_PATH) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, _, value = line.strip().partition("=")
                os.environ[key] = value

# ── Models (lazy load) ──
yolo_model = None
rock_classifier = None
qwen_model = None
qwen_processor = None
api_client = None


def load_models():
    global yolo_model, rock_classifier, qwen_model, qwen_processor, api_client
    from ultralytics import YOLO
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    import anthropic

    log.info("Loading YOLO segmentation...")
    yolo_model = YOLO(str(PROJECT_ROOT / "models" / "kern_yolo_seg" / "best.pt"))
    log.info("YOLO seg loaded")

    cls_path = PROJECT_ROOT / "runs" / "classify" / "rock_35_class" / "weights" / "best.pt"
    if cls_path.exists():
        log.info("Loading Rock Classifier...")
        rock_classifier = YOLO(str(cls_path))
        log.info(f"Rock Classifier loaded ({len(rock_classifier.names)} classes)")

    log.info("Loading Qwen3-VL-8B...")
    qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    qwen_processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
    log.info("Qwen3-VL loaded")

    api_client = anthropic.Anthropic()
    log.info("API client ready")


# ── Rock names RU ──
ROCK_NAMES_RU = {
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


def translate_rock(name):
    low = name.lower()
    if low in ROCK_NAMES_RU:
        return ROCK_NAMES_RU[low]
    return ROCK_NAMES_RU.get(low.replace(" ", "_").replace("-", "_"), name)


# ── Pipeline functions ──

def crop_to_base64(crop_array, rotate_vertical=False):
    img = Image.fromarray(crop_array).convert("RGB")
    if rotate_vertical and img.width > img.height:
        img = img.rotate(90, expand=True)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    import base64
    return base64.b64encode(buf.getvalue()).decode()


def run_vlm(image_pil, prompt, max_tokens=512):
    messages = [{"role": "user", "content": [{"type": "image", "image": image_pil}, {"type": "text", "text": prompt}]}]
    inputs = qwen_processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(qwen_model.device)
    inputs.pop("token_type_ids", None)
    input_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        gen = qwen_model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return qwen_processor.decode(gen[0][input_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)


def segment_cores(image, confidence=0.25):
    results = yolo_model.predict(source=image, imgsz=1024, conf=confidence, verbose=False)
    result = results[0]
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
    return cores


def classify_rock(crop):
    if rock_classifier is None:
        return {"rock_type": "-", "confidence": 0, "top5": []}
    img = Image.fromarray(crop).convert("RGB").resize((512, 512))
    results = rock_classifier.predict(source=np.array(img), verbose=False)
    r = results[0]
    if r.probs is not None:
        top1_idx = r.probs.top1
        top1_conf = float(r.probs.top1conf)
        name = rock_classifier.names[top1_idx]
        top5 = []
        for idx, conf in zip(r.probs.top5, r.probs.top5conf.tolist()):
            orig = rock_classifier.names[idx]
            top5.append({"class": translate_rock(orig), "class_en": orig, "confidence": round(conf * 100, 1)})
        return {"rock_type": translate_rock(name), "rock_type_en": name, "confidence": round(top1_conf * 100, 1), "top5": top5}
    return {"rock_type": "-", "confidence": 0, "top5": []}


OBSERVATION_PROMPT = """Проанализируй этот фрагмент бурового керна. Опиши ТОЛЬКО то, что видишь визуально.
НЕ интерпретируй литологию и тип породы. Просто опиши наблюдения.

Верни JSON:
{
  "цвет": "основной цвет керна",
  "доп_цвета": ["список других видимых цветов"],
  "зернистость": "мелкая/средняя/крупная/переменная",
  "структура": ["массивная", "слоистая", "полосчатая", "брекчированная", и т.д.],
  "трещиноватость": "нет/слабая/умеренная/сильная/интенсивная",
  "углы_трещин": ["горизонтальные", "вертикальные", "под углом ~45°"],
  "прожилки": [{"цвет": "белый", "толщина_мм": "1-3", "частота": "редкие/умеренно/много"}],
  "окисление": "нет/локальные бурые пятна/повсеместное",
  "поверхность": "свежая/выветрелая/полированная/шероховатая",
  "включения": [{"цвет": "...", "размер_мм": "...", "форма": "..."}],
  "примечания": "другие видимые особенности"
}
Только JSON."""


def describe_observation(crop):
    pil = Image.fromarray(crop).convert("RGB")
    resp = run_vlm(pil, OBSERVATION_PROMPT, max_tokens=600)
    try:
        m = re.search(r"\{[\s\S]*\}", resp)
        if m:
            return json.loads(m.group())
    except Exception:
        pass
    return {"raw_response": resp}


LITHOLOGY_PROMPT = """Ты эксперт-геолог. Проанализируй фото бурового керна (сухой{wet_note}).
Интервал: {interval_from}-{interval_to} м, длина рейса: {run_length} м.

## Визуальные наблюдения (Qwen VLM):
{observations}

## Заполни ВСЕ поля строго по методике ТКС:
1. Порода — тип породы
2. Цвет породы
3. Структура — Афанитовая / Стекловатая / Миндалекаменная / Порфировая / Обломочная / Гранобластическая / Порфиробластическая
4. Размер зерна — очень тонкозернистая / мелкозернистая / среднезернистая / крупнозернистая
5. Текстура — массивная / слоистая / полосчатая / брекчиевидная / флюидальная / прожилковая / сетчатая
6. Вторичные изменения — серицитизация / хлоритизация / силицификация / карбонатизация / эпидотизация / нет
7. Прожилкование — описание или "Не наблюдается"
8. Минерализация (рудные минералы — сульфиды, оксиды):
   - наличие: Не наблюдается / Единичные признаки / Редкая / Умеренная / Интенсивная
   - тип: Вкрапленная / Прожилковая / Прожилково-вкрапленная / Гнездовая / "-"
   - распределение: Равномерная / Неравномерная / Локальная / "-"
   - интенсивность_процент: 0-100
9. Трещиноватость — слабая / умеренная / сильная / очень сильная
10. SCR — суммарная длина кусков ≥3-4см (МЕТРЫ)
11. RQD — суммарная длина кусков >10см (МЕТРЫ)
12. Трещины по углам: 0-30°, 30-60°, 60-90°
13. Описание — связное описание интервала

JSON:
{{
  "порода": "", "цвет": "", "структура": "", "размер_зерна": "", "текстура": "",
  "вторичные_изменения": "", "прожилкование": "",
  "минерализация": {{"наличие": "", "тип": "", "распределение": "", "интенсивность_процент": 0}},
  "трещиноватость": "", "scr_м": 0, "rqd_м": 0,
  "трещины_0_30": 0, "трещины_30_60": 0, "трещины_60_90": 0,
  "описание": ""
}}
ВАЖНО: SCR и RQD в МЕТРАХ. Минерализация — только рудные (сульфиды/оксиды). Только JSON."""


def analyze_lithology(dry_crop, wet_crop, obs, interval_from, interval_to):
    import base64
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
    has_wet = wet_crop is not None
    prompt = LITHOLOGY_PROMPT.format(
        observations=obs_text, interval_from=interval_from, interval_to=interval_to,
        run_length=run_length, wet_note=" + мокрый" if has_wet else "",
    )
    dry_b64 = crop_to_base64(dry_crop)
    content = [
        {"type": "text", "text": "Фото СУХОГО керна:"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": dry_b64}},
    ]
    if has_wet:
        wet_b64 = crop_to_base64(wet_crop)
        content.append({"type": "text", "text": "Фото МОКРОГО керна:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": wet_b64}})
    content.append({"type": "text", "text": prompt})

    try:
        resp = api_client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=2000,
            messages=[{"role": "user", "content": content}],
        )
        m = re.search(r"\{[\s\S]*\}", resp.content[0].text)
        if m:
            return json.loads(m.group())
    except Exception as e:
        log.error(f"  API error: {e}")
    return {"error": "API failed"}


def generate_tray_description(litho_results, depth_from, depth_to):
    if not litho_results:
        return "-"
    parts = []
    for i, litho in enumerate(litho_results, 1):
        if litho.get("error"):
            continue
        info = []
        for k in ("порода", "цвет", "структура", "текстура", "вторичные_изменения", "трещиноватость"):
            v = litho.get(k)
            if v and v not in ("нет", "-", "Не наблюдается"):
                info.append(f"{k}: {v}")
        miner = litho.get("минерализация", {})
        if isinstance(miner, dict) and miner.get("наличие") and miner["наличие"] not in ("Не наблюдается", "Визуально не наблюдается", "-"):
            info.append(f"минерализация: {miner['наличие']}")
        if info:
            parts.append(f"Керн {i}: {'; '.join(info)}")
    if not parts:
        return "-"

    run_length = round(depth_to - depth_from, 2)
    prompt = f"""Ты эксперт-геолог. На основе данных по кернам составь ОДНО связное описание интервала {depth_from}-{depth_to} м ({run_length} м).

Данные:
{chr(10).join(parts)}

Требования ТКС:
- Описание на весь интервал (от бирки до бирки)
- Стиль: геологический, лаконичный
- Укажи: породу, цвет, структуру, текстуру, изменения, прожилкование, минерализацию, трещиноватость
- 2-4 предложения, русский язык

Только текст описания."""

    try:
        resp = api_client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text.strip()
    except Exception as e:
        log.error(f"  Description API error: {e}")
        descs = [l.get("описание", "") for l in litho_results if l.get("описание")]
        return descs[0] if descs else "-"


# ── Excel export (same as app) ──

def save_tray_excel(cores_data, litho_results, tray_info, output_path):
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
    from openpyxl.utils import get_column_letter

    site_name = tray_info.get("site", "Жосабай")
    well_name = tray_info.get("well", "-")
    depth_from = tray_info["interval_from"]
    depth_to = tray_info["interval_to"]
    run_length = round(depth_to - depth_from, 2)

    wb = Workbook()
    ws = wb.active
    ws.title = "Литология"

    header_font = Font(name="Calibri", bold=True, size=10)
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    data_align = Alignment(vertical="top", wrap_text=True)
    num_align = Alignment(horizontal="center", vertical="top")
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )
    header_fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")

    row1_headers = [
        "Участок", "Скважина", "от, м\n(по биркам)", "до, м\n(по биркам)",
        "длина, м", "выход\nкерна, м", "SCR", "RQD",
        "Кол-во\nтрещин\n0-30°", "Кол-во\nтрещин\n30-60°", "Кол-во\nтрещин\n60-90°",
        "Порода", "Цвет\nпороды", "Структура", "Размер\nзерна", "Текстура",
        "Вторичные\nизменения", "Прожил-\nкование",
        "Минерализация", None, None, None,
        "Трещино-\nватость", "Описание",
    ]
    row2_sub = [
        None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None, None,
        None, None,
        "Наличие\nминера-\nлизации", "Тип\n(форма)", "Распреде-\nление", "Интенсив-\nность, %",
        None, None,
    ]

    for col_idx, header in enumerate(row1_headers, 1):
        if header is not None:
            cell = ws.cell(row=1, column=col_idx, value=header)
            cell.font = header_font
            cell.alignment = header_align
            cell.border = thin_border
            cell.fill = header_fill

    for col_idx, sub in enumerate(row2_sub, 1):
        cell = ws.cell(row=2, column=col_idx)
        if sub is not None:
            cell.value = sub
        cell.font = header_font
        cell.alignment = header_align
        cell.border = thin_border
        cell.fill = header_fill

    for col in range(1, 19):
        ws.merge_cells(start_row=1, start_column=col, end_row=2, end_column=col)
    ws.merge_cells(start_row=1, start_column=19, end_row=1, end_column=22)
    ws.merge_cells(start_row=1, start_column=23, end_row=2, end_column=23)
    ws.merge_cells(start_row=1, start_column=24, end_row=2, end_column=24)

    # ── Sheet 1: per-core detail ──
    for row_idx, core in enumerate(cores_data, 3):
        litho = core.get("lithology", {})
        miner = litho.get("минерализация", {})
        if not isinstance(miner, dict):
            miner = {"наличие": str(miner)}
        core_len = round(core.get("depth_to", 0) - core.get("depth_from", 0), 2)

        data = [
            site_name, well_name,
            core.get("depth_from", 0), core.get("depth_to", 0),
            core_len, core_len,
            litho.get("scr_м", 0) if isinstance(litho.get("scr_м"), (int, float)) else 0,
            litho.get("rqd_м", 0) if isinstance(litho.get("rqd_м"), (int, float)) else 0,
            int(litho.get("трещины_0_30", 0)) if isinstance(litho.get("трещины_0_30"), (int, float)) else 0,
            int(litho.get("трещины_30_60", 0)) if isinstance(litho.get("трещины_30_60"), (int, float)) else 0,
            int(litho.get("трещины_60_90", 0)) if isinstance(litho.get("трещины_60_90"), (int, float)) else 0,
            litho.get("порода", "-"), litho.get("цвет", "-"),
            litho.get("структура", "-"), litho.get("размер_зерна", "-"),
            litho.get("текстура", "-"), litho.get("вторичные_изменения", "-"),
            litho.get("прожилкование", "-"),
            miner.get("наличие", "-"), miner.get("тип", "-"),
            miner.get("распределение", "-"), miner.get("интенсивность_процент", 0),
            litho.get("трещиноватость", "-"), litho.get("описание", "-"),
        ]
        for col_idx, val in enumerate(data, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.border = thin_border
            if col_idx in (3, 4, 5, 6, 7, 8, 9, 10, 11, 22):
                cell.alignment = num_align
                if isinstance(val, (int, float)):
                    cell.number_format = "0.00" if col_idx in (3, 4, 5, 6, 7, 8) else "0"
            else:
                cell.alignment = data_align
        ws.row_dimensions[row_idx].height = 60

    col_widths = {
        1: 12, 2: 14, 3: 10, 4: 10, 5: 10, 6: 10, 7: 8, 8: 8,
        9: 10, 10: 10, 11: 10, 12: 18, 13: 16, 14: 18, 15: 16,
        16: 16, 17: 18, 18: 18, 19: 18, 20: 16, 21: 16, 22: 14,
        23: 14, 24: 60,
    }
    for col, w in col_widths.items():
        ws.column_dimensions[get_column_letter(col)].width = w
    ws.row_dimensions[1].height = 40
    ws.row_dimensions[2].height = 40
    ws.freeze_panes = "A3"

    # ── Sheet 2: summary (one row for whole tray) ──
    ws2 = wb.create_sheet(title="Сводка")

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

    # Aggregate
    all_litho = [c.get("lithology", {}) for c in cores_data]
    def most(lst): return Counter(lst).most_common(1)[0][0] if lst else "-"

    rock_types = [l.get("порода", "-") for l in all_litho if l.get("порода")]
    colors = [l.get("цвет", "-") for l in all_litho if l.get("цвет")]
    structures = [l.get("структура", "-") for l in all_litho if l.get("структура")]
    grains = [l.get("размер_зерна", "-") for l in all_litho if l.get("размер_зерна")]
    textures = [l.get("текстура", "-") for l in all_litho if l.get("текстура")]
    alts = [l.get("вторичные_изменения", "-") for l in all_litho if l.get("вторичные_изменения") and l["вторичные_изменения"] != "нет"]
    veins = [l.get("прожилкование", "-") for l in all_litho if l.get("прожилкование") and l["прожилкование"] != "Не наблюдается"]
    fracts = [l.get("трещиноватость", "-") for l in all_litho if l.get("трещиноватость")]

    total_scr = sum(l.get("scr_м", 0) for l in all_litho if isinstance(l.get("scr_м"), (int, float)))
    total_rqd = sum(l.get("rqd_м", 0) for l in all_litho if isinstance(l.get("rqd_м"), (int, float)))
    total_f030 = sum(l.get("трещины_0_30", 0) for l in all_litho if isinstance(l.get("трещины_0_30"), (int, float)))
    total_f3060 = sum(l.get("трещины_30_60", 0) for l in all_litho if isinstance(l.get("трещины_30_60"), (int, float)))
    total_f6090 = sum(l.get("трещины_60_90", 0) for l in all_litho if isinstance(l.get("трещины_60_90"), (int, float)))

    miner_all = [l.get("минерализация", {}) for l in all_litho]
    miner_all = [m if isinstance(m, dict) else {"наличие": str(m)} for m in miner_all]
    miner_sig = [m for m in miner_all if m.get("наличие") and m["наличие"] not in ("Не наблюдается", "Визуально не наблюдается", "-")]
    best_m = max(miner_sig, key=lambda m: m.get("интенсивность_процент", 0)) if miner_sig else {"наличие": "Визуально не наблюдается", "тип": "-", "распределение": "-", "интенсивность_процент": 0}

    # Generate unified description
    log.info("  Generating unified description...")
    unified_desc = generate_tray_description(litho_results, depth_from, depth_to)

    summary_data = [
        site_name, well_name, depth_from, depth_to, run_length,
        round(total_scr + total_rqd, 2) if total_scr or total_rqd else run_length,
        round(total_scr, 2), round(total_rqd, 2),
        int(total_f030), int(total_f3060), int(total_f6090),
        most(rock_types), most(colors), most(structures), most(grains), most(textures),
        most(alts) if alts else "нет", most(veins) if veins else "Не наблюдается",
        best_m.get("наличие", "-"), best_m.get("тип", "-"),
        best_m.get("распределение", "-"), best_m.get("интенсивность_процент", 0),
        most(fracts), unified_desc,
    ]

    for col_idx, val in enumerate(summary_data, 1):
        cell = ws2.cell(row=3, column=col_idx, value=val)
        cell.border = thin_border
        if col_idx in (3, 4, 5, 6, 7, 8, 9, 10, 11, 22):
            cell.alignment = num_align
            if isinstance(val, (int, float)):
                cell.number_format = "0.00" if col_idx in (3, 4, 5, 6, 7, 8) else "0"
        else:
            cell.alignment = data_align

    for col, w in col_widths.items():
        ws2.column_dimensions[get_column_letter(col)].width = w
    ws2.row_dimensions[1].height = 40
    ws2.row_dimensions[2].height = 40
    ws2.row_dimensions[3].height = 100
    ws2.freeze_panes = "A3"

    wb.save(output_path)
    log.info(f"  Saved: {output_path}")


# ── Process one tray ──

def process_tray(well, tray_pair, tray_idx, total_trays, output_dir):
    dry_file = tray_pair["dry_file"]
    wet_file = tray_pair.get("wet_file")
    interval_from = tray_pair["interval_from"]
    interval_to = tray_pair["interval_to"]

    log.info(f"\n{'='*60}")
    log.info(f"  ЛОТОК {tray_idx+1}/{total_trays}: {dry_file}  [{interval_from}-{interval_to} м]")
    log.info(f"{'='*60}")

    # 1) Load images
    log.info("  Loading images from MinIO...")
    dry_pil = minio_client.get_photo(well, dry_file, "dry")
    dry_pil = ImageOps.exif_transpose(dry_pil)
    dry_np = np.array(dry_pil.convert("RGB"))
    h, w = dry_np.shape[:2]
    if max(h, w) > 2000:
        scale = 2000 / max(h, w)
        dry_np = np.array(Image.fromarray(dry_np).resize((int(w * scale), int(h * scale))))

    wet_np = None
    if wet_file:
        try:
            wet_pil = minio_client.get_photo(well, wet_file, "wet")
            wet_pil = ImageOps.exif_transpose(wet_pil)
            wet_np = np.array(wet_pil.convert("RGB"))
            h2, w2 = wet_np.shape[:2]
            if max(h2, w2) > 2000:
                scale = 2000 / max(h2, w2)
                wet_np = np.array(Image.fromarray(wet_np).resize((int(w2 * scale), int(h2 * scale))))
        except Exception as e:
            log.warning(f"  Wet image failed: {e}")

    # 2) OCR
    log.info("  OCR бирок (Qwen)...")
    tray_info_ocr = {}
    try:
        tray_info_ocr = extract_tray_info_simple(Image.fromarray(dry_np).convert("RGB"))
    except Exception as e:
        log.warning(f"  OCR failed: {e}")
    site = tray_info_ocr.get("site", "Жосабай")
    well_name = tray_info_ocr.get("well", well)

    # 3) YOLO segmentation (dry)
    log.info("  YOLO сегментация (dry)...")
    dry_cores = segment_cores(dry_np)
    log.info(f"  Найдено {len(dry_cores)} кернов (dry)")

    # 4) YOLO segmentation (wet) + pairing
    wet_cores = []
    if wet_np is not None:
        log.info("  YOLO сегментация (wet)...")
        wet_cores = segment_cores(wet_np)
        log.info(f"  Найдено {len(wet_cores)} кернов (wet)")

    # Pair dry+wet by order
    paired = []
    for i, dc in enumerate(dry_cores):
        wc_crop = wet_cores[i]["crop"] if i < len(wet_cores) else None
        paired.append({"dry_crop": dc["crop"], "wet_crop": wc_crop, "order": dc["order"]})

    if not paired:
        log.warning("  Нет кернов — пропуск")
        return None

    # 5) Process each core
    num_cores = len(paired)
    run_length = interval_to - interval_from
    depth_per_core = run_length / num_cores if num_cores > 0 else 0

    cores_data = []
    litho_results = []
    for i, p in enumerate(paired):
        core_from = round(interval_from + i * depth_per_core, 2)
        core_to = round(core_from + depth_per_core, 2)
        log.info(f"  Керн {i+1}/{num_cores} [{core_from}-{core_to} м]")

        # YOLO classification
        rock_cls = classify_rock(p["dry_crop"])
        log.info(f"    Порода (YOLO): {rock_cls['rock_type']} ({rock_cls['confidence']}%)")

        # Qwen observations
        log.info(f"    Наблюдения (Qwen)...")
        obs = describe_observation(p["dry_crop"])

        # API lithology
        log.info(f"    Литология (API)...")
        litho = analyze_lithology(p["dry_crop"], p["wet_crop"], obs, core_from, core_to)
        log.info(f"    Порода (API): {litho.get('порода', '?')}")

        litho_results.append(litho)
        cores_data.append({
            "number": i + 1,
            "depth_from": core_from,
            "depth_to": core_to,
            "rock_classification": rock_cls,
            "observations": obs,
            "lithology": litho,
        })

    # 6) Save Excel
    tray_meta = {
        "site": site,
        "well": well_name,
        "interval_from": interval_from,
        "interval_to": interval_to,
    }

    fname = f"tray_{tray_idx+1:02d}_{interval_from}-{interval_to}.xlsx"
    out_path = output_dir / fname
    save_tray_excel(cores_data, litho_results, tray_meta, out_path)
    return out_path


def extract_tray_info_simple(image_pil):
    """OCR тегов через Qwen."""
    prompt = """Это фото лотка с геологическим керном. Прочитай бирки.
Найди: участок, номер скважины, глубину ОТ и ДО (м), дату.
Верни JSON:
{"site": "участок", "well": "скважина", "depth_from": число, "depth_to": число, "date": "дата или null"}
Только JSON."""
    resp = run_vlm(image_pil, prompt, max_tokens=512)
    try:
        m = re.search(r"\{[\s\S]*\}", resp)
        if m:
            data = json.loads(m.group())
            if isinstance(data.get("depth_from"), str):
                data["depth_from"] = float(data["depth_from"].replace(",", "."))
            if isinstance(data.get("depth_to"), str):
                data["depth_to"] = float(data["depth_to"].replace(",", "."))
            return data
    except Exception:
        pass
    return {}


# ── Main ──

def main():
    parser = argparse.ArgumentParser(description="Batch process all trays for a well")
    parser.add_argument("--well", required=True, help="Well name, e.g. ZHS_001_25")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--start", type=int, default=0, help="Start from tray index (0-based, for resuming)")
    args = parser.parse_args()

    well = args.well
    output_dir = PROJECT_ROOT / "reports" / well
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Well: {well}")
    log.info(f"Output: {output_dir}")

    # Load models once
    load_models()

    # Get tray pairs
    pairs = minio_client.match_dry_wet(well)
    total = len(pairs)
    log.info(f"Лотков: {total}")

    if args.start > 0:
        log.info(f"Продолжаем с лотка {args.start + 1}")

    t0 = time.time()
    done = 0
    errors = 0

    for idx in range(args.start, total):
        try:
            result = process_tray(well, pairs[idx], idx, total, output_dir)
            if result:
                done += 1
        except Exception as e:
            log.error(f"  ОШИБКА лоток {idx+1}: {e}")
            errors += 1

        elapsed = time.time() - t0
        avg = elapsed / (idx - args.start + 1)
        remaining = avg * (total - idx - 1)
        log.info(f"\n  Прогресс: {idx+1}/{total} | Готово: {done} | Ошибки: {errors} | Среднее: {avg:.0f}с | Осталось: {remaining/60:.0f} мин\n")

    elapsed = time.time() - t0
    log.info(f"\n{'='*60}")
    log.info(f"ГОТОВО: {well}")
    log.info(f"  Обработано: {done}/{total} лотков")
    log.info(f"  Ошибки: {errors}")
    log.info(f"  Время: {elapsed/60:.1f} мин")
    log.info(f"  Отчёты: {output_dir}")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
