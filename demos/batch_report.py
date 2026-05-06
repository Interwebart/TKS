#!/usr/bin/env python3
"""
Batch Core Report — Gradio приложение
Загрузка фото ящиков → автоматический отчет в Excel

Порт: 7871
"""

import logging
import sys
import base64
import os
import json
import re
import tempfile
from io import BytesIO
from pathlib import Path
from collections import Counter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import anthropic
import pandas as pd

# === Load env ===
ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    with open(ENV_PATH) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, _, value = line.strip().partition("=")
                os.environ[key] = value

# === Load Models ===
YOLO_PATH = Path(__file__).parent / "models" / "kern_yolo_seg" / "best.pt"

logger.info("Loading YOLO segmentation (CPU)...")
yolo_model = YOLO(str(YOLO_PATH))
yolo_model.to("cpu")
logger.info("YOLO loaded on CPU!")

logger.info("Loading Qwen3-VL...")
qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-8B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa"
)
qwen_processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
logger.info("Qwen3-VL loaded!")

api_client = anthropic.Anthropic()
logger.info("All models ready!")


# === Core Functions ===

def run_vlm(image_pil, prompt, max_tokens=512):
    messages = [{"role": "user", "content": [{"type": "image", "image": image_pil}, {"type": "text", "text": prompt}]}]
    inputs = qwen_processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(qwen_model.device)
    inputs.pop("token_type_ids", None)
    input_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        generated_ids = qwen_model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return qwen_processor.decode(generated_ids[0][input_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)


def crop_to_base64(crop_array, rotate_vertical=False):
    img = Image.fromarray(crop_array).convert("RGB")
    if rotate_vertical and img.width > img.height:
        img = img.rotate(90, expand=True)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def segment_cores(image, confidence=0.25):
    results = yolo_model.predict(source=image, imgsz=1024, conf=confidence, device="cpu", verbose=False)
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
                cores.append({
                    "id": i, "bbox": [x1, y1, x2, y2],
                    "y_center": (y1 + y2) / 2,
                    "confidence": float(conf), "crop": crop
                })
    cores.sort(key=lambda c: c["y_center"])
    for idx, c in enumerate(cores):
        c["order"] = idx + 1
    return annotated, cores


def extract_tray_info(image_pil):
    prompt = """Это фото лотка с геологическим керном. Прочитай ВСЕ бирки на лотке.
Найди и извлеки:
- Участок/месторождение
- Номер скважины
- Глубину ОТ и ДО в метрах
- Дату (если есть)

Верни JSON:
{"site": "название участка", "well": "номер скважины", "depth_from": число, "depth_to": число, "date": "дата или null"}
ВАЖНО: depth_from и depth_to должны быть числами! Только JSON."""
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
Верни JSON:
{
  "цвет": "основной цвет",
  "доп_цвета": ["список"],
  "зернистость": "мелкая/средняя/крупная",
  "структура": ["массивная", "слоистая", "полосчатая"],
  "трещиноватость": "нет/слабая/умеренная/сильная",
  "углы_трещин": ["список"],
  "прожилки": [{"цвет": "...", "толщина_мм": "...", "частота": "..."}],
  "окисление": "нет/локальные/повсеместное",
  "поверхность": "свежая/выветрелая",
  "включения": [{"цвет": "...", "размер_мм": "...", "форма": "..."}],
  "примечания": "другие особенности"
}
Только JSON."""


LITHOLOGY_PROMPT = """Ты эксперт-геолог. Проанализируй этот фрагмент бурового керна.

## Наблюдения:
{observations}

## Задачи:
1. ЛИТОЛОГИЯ: тип породы, минеральный состав, вторичные изменения
2. RQD (0-100%): качество керна
3. FF: трещин на 1 погонный метр

## Формат (JSON):
{{
  "литология": {{"тип_породы": "...", "описание": "...", "минералы": ["список"], "вторичные_изменения": ["список"]}},
  "rqd": {{"значение_процент": число, "категория": "..."}},
  "ff": {{"трещин_на_метр": число, "углы": ["список"], "заполнение": "..."}},
  "примечания": "..."
}}
Только JSON."""


def describe_core_observation(crop):
    crop_pil = Image.fromarray(crop).convert("RGB")
    response = run_vlm(crop_pil, OBSERVATION_PROMPT, max_tokens=600)
    try:
        match = re.search(r'\{[\s\S]*\}', response)
        if match:
            return json.loads(match.group())
    except:
        pass
    return {"raw_response": response}


def analyze_single_core_lithology(crop, obs):
    obs_text = f"""- Цвет: {obs.get('цвет', '-')}
- Зернистость: {obs.get('зернистость', '-')}
- Структура: {', '.join(obs.get('структура', [])) if isinstance(obs.get('структура'), list) else obs.get('структура', '-')}
- Трещиноватость: {obs.get('трещиноватость', '-')}
- Прожилки: {obs.get('прожилки', '-')}
- Окисление: {obs.get('окисление', '-')}
- Поверхность: {obs.get('поверхность', '-')}
- Примечания: {obs.get('примечания', '-')}"""

    prompt = LITHOLOGY_PROMPT.format(observations=obs_text)
    img_b64 = crop_to_base64(crop)

    try:
        response = api_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                    {"type": "text", "text": prompt}
                ]
            }]
        )
        result_text = response.content[0].text
        match = re.search(r'\{[\s\S]*\}', result_text)
        if match:
            return json.loads(match.group())
    except Exception as e:
        logger.error(f"API error: {e}")
    return {"error": str(e) if 'e' in dir() else "Failed"}


def build_excel(all_trays_data):
    """Собирает Excel из данных всех ящиков."""
    all_rows = []
    for tray in all_trays_data:
        ocr = tray["ocr"]
        well = ocr.get("well", "")
        site = ocr.get("site", "")
        depth_from = ocr.get("depth_from", 0) or 0
        depth_to = ocr.get("depth_to", 0) or 0

        for core in tray["cores"]:
            obs = core.get("observations", {})
            litho = core.get("lithology", {})
            litho_info = litho.get("литология", {})
            rqd_info = litho.get("rqd", {})
            ff_info = litho.get("ff", {})

            # Build description
            parts = []
            if litho_info.get("тип_породы"):
                parts.append(f"Порода: {litho_info['тип_породы']}")
            if litho_info.get("описание"):
                parts.append(litho_info["описание"])
            if obs.get("цвет"):
                parts.append(f"Цвет: {obs['цвет']}")
            if obs.get("зернистость"):
                parts.append(f"Зернистость: {obs['зернистость']}")
            if obs.get("трещиноватость"):
                parts.append(f"Трещиноватость: {obs['трещиноватость']}")
            if litho_info.get("минералы") and isinstance(litho_info["минералы"], list):
                parts.append(f"Минералы: {', '.join(litho_info['минералы'])}")
            if litho_info.get("вторичные_изменения") and isinstance(litho_info["вторичные_изменения"], list):
                parts.append(f"Изменения: {', '.join(litho_info['вторичные_изменения'])}")
            if obs.get("окисление") and obs["окисление"] != "нет":
                parts.append(f"Окисление: {obs['окисление']}")
            if obs.get("примечания"):
                parts.append(obs["примечания"])

            description = ". ".join(parts) if parts else "-"

            all_rows.append({
                "Участок": site,
                "Скважина": well,
                "Ящик от, м": depth_from,
                "Ящик до, м": depth_to,
                "Керн №": core["number"],
                "от, м": core["depth_from"],
                "до, м": core["depth_to"],
                "длина, м": round(core["depth_to"] - core["depth_from"], 2),
                "Литология": litho_info.get("тип_породы", "-"),
                "RQD, %": rqd_info.get("значение_процент", "-"),
                "RQD категория": rqd_info.get("категория", "-"),
                "FF, тр/м": ff_info.get("трещин_на_метр", "-"),
                "Описание": description,
            })

    df = pd.DataFrame(all_rows)

    # Summary
    summary_rows = [
        ["СВОДНЫЙ ОТЧЕТ", ""],
        ["", ""],
        ["Всего ящиков", len(all_trays_data)],
        ["Всего кернов", len(all_rows)],
    ]

    # RQD stats
    rqd_vals = [r["RQD, %"] for r in all_rows if isinstance(r["RQD, %"], (int, float))]
    if rqd_vals:
        summary_rows.append(["Средний RQD, %", round(sum(rqd_vals) / len(rqd_vals), 1)])
        summary_rows.append(["Min RQD, %", min(rqd_vals)])
        summary_rows.append(["Max RQD, %", max(rqd_vals)])

    # Rock types
    rock_counts = Counter(r["Литология"] for r in all_rows if r["Литология"] != "-")
    if rock_counts:
        summary_rows.append(["", ""])
        summary_rows.append(["ПОРОДЫ", ""])
        for rock, count in rock_counts.most_common():
            summary_rows.append([rock, count])

    df_summary = pd.DataFrame(summary_rows, columns=["Параметр", "Значение"])

    # Write Excel
    output_path = tempfile.mktemp(suffix=".xlsx")
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Литология', index=False)
        df_summary.to_excel(writer, sheet_name='Сводка', index=False)

    return output_path


def process_single_image(image_pil, tray_number, num_trays, confidence, progress_callback=None):
    """Обработка одного фото ящика. Возвращает dict с результатами."""
    # Apply EXIF orientation
    image_pil = ImageOps.exif_transpose(image_pil)
    image = np.array(image_pil.convert("RGB"))

    # Resize
    h, w = image.shape[:2]
    if max(h, w) > 2000:
        scale = 2000 / max(h, w)
        image = np.array(Image.fromarray(image).resize((int(w * scale), int(h * scale))))

    # 1. OCR
    if progress_callback:
        progress_callback(f"Ящик {tray_number}: OCR бирок...")
    ocr = extract_tray_info(Image.fromarray(image))
    logger.info(f"Tray {tray_number} OCR: {ocr}")

    depth_from = ocr.get("depth_from", 0) or 0
    depth_to = ocr.get("depth_to", 0) or 0

    # 2. Segmentation
    if progress_callback:
        progress_callback(f"Ящик {tray_number}: сегментация...")
    annotated, cores = segment_cores(image, confidence)
    num_cores = len(cores)
    logger.info(f"Tray {tray_number}: found {num_cores} cores")

    if num_cores == 0:
        return {
            "tray_number": tray_number,
            "ocr": ocr,
            "annotated": annotated,
            "cores": [],
            "status": "no_cores"
        }

    # Calculate depth per core
    depth_interval = depth_to - depth_from
    depth_per_core = depth_interval / num_cores if num_cores > 0 and depth_interval > 0 else 0

    # 3. Process each core
    cores_data = []
    for i, core in enumerate(cores):
        if progress_callback:
            progress_callback(f"Ящик {tray_number}: керн {i+1}/{num_cores} — наблюдения...")

        # Qwen observation
        obs = describe_core_observation(core["crop"])

        # Depth
        core_depth_from = depth_from + i * depth_per_core
        core_depth_to = core_depth_from + depth_per_core

        # API lithology
        if progress_callback:
            progress_callback(f"Ящик {tray_number}: керн {i+1}/{num_cores} — литология...")
        litho = analyze_single_core_lithology(core["crop"], obs)

        cores_data.append({
            "number": i + 1,
            "depth_from": round(core_depth_from, 2),
            "depth_to": round(core_depth_to, 2),
            "observations": obs,
            "lithology": litho
        })

    return {
        "tray_number": tray_number,
        "ocr": ocr,
        "annotated": annotated,
        "cores": cores_data,
        "status": "ok"
    }


# === Gradio Interface ===

def run_batch(files, confidence, progress=gr.Progress()):
    """Main batch processing function."""
    if not files:
        return None, "Загрузите хотя бы одно изображение"

    num_files = len(files)
    all_trays = []
    log_lines = []

    def log(msg):
        log_lines.append(msg)
        logger.info(msg)

    progress(0, desc="Начинаем обработку...")

    for idx, file_path in enumerate(files):
        progress((idx) / num_files, desc=f"Ящик {idx+1}/{num_files}...")
        log(f"\n{'='*50}")
        log(f"Ящик {idx+1}/{num_files}: {Path(file_path).name}")
        log(f"{'='*50}")

        image_pil = Image.open(file_path)

        def progress_cb(msg):
            log(msg)
            progress((idx + 0.5) / num_files, desc=msg)

        result = process_single_image(
            image_pil,
            tray_number=idx + 1,
            num_trays=num_files,
            confidence=confidence,
            progress_callback=progress_cb
        )

        ocr = result["ocr"]
        num_cores = len(result["cores"])

        log(f"OCR: {ocr.get('well', '?')}, {ocr.get('depth_from', '?')}-{ocr.get('depth_to', '?')} м")
        log(f"Кернов найдено: {num_cores}")

        if result["status"] == "no_cores":
            log("ВНИМАНИЕ: керны не найдены!")
        else:
            for core in result["cores"]:
                litho = core.get("lithology", {}).get("литология", {})
                rqd = core.get("lithology", {}).get("rqd", {})
                log(f"  Керн {core['number']}: {litho.get('тип_породы', '?')} | RQD: {rqd.get('значение_процент', '?')}%")

        all_trays.append(result)

    progress(0.95, desc="Генерация Excel...")

    # Build Excel
    excel_path = build_excel(all_trays)

    # Summary text
    total_cores = sum(len(t["cores"]) for t in all_trays)
    log(f"\n{'='*50}")
    log(f"ГОТОВО! Ящиков: {num_files}, Кернов: {total_cores}")
    log(f"Excel: {excel_path}")

    progress(1.0, desc="Готово!")

    return excel_path, "\n".join(log_lines)


# === UI ===
with gr.Blocks(title="Batch Core Report", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Batch Core Report")
    gr.Markdown("Загрузите фото ящиков → автоматический отчет в Excel")

    with gr.Row():
        with gr.Column(scale=1):
            files_input = gr.File(
                label="Фото ящиков",
                file_count="multiple",
                file_types=["image"],
                type="filepath"
            )
            confidence = gr.Slider(0.05, 1.0, value=0.25, step=0.05, label="YOLO Confidence")
            btn = gr.Button("Запустить анализ", variant="primary", size="lg")

        with gr.Column(scale=2):
            excel_output = gr.File(label="Excel отчет")
            log_output = gr.Textbox(label="Лог обработки", lines=20, max_lines=50)

    btn.click(run_batch, [files_input, confidence], [excel_output, log_output])

demo.launch(server_name="0.0.0.0", server_port=7871)
