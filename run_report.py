#!/usr/bin/env python3
"""
Core Report — простой скрипт
Берёт фото ящика → OCR + сегментация + литология → Excel

Использование:
  python run_report.py <image_path>
  python run_report.py <image1> <image2> ...
  python run_report.py <directory_with_images>
"""

import sys
import os
import json
import re
import base64
import logging
from io import BytesIO
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
log = logging.getLogger(__name__)

# === Load .env ===
ENV_PATH = Path(__file__).parent / ".env"
if ENV_PATH.exists():
    with open(ENV_PATH) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, _, value = line.strip().partition("=")
                os.environ[key] = value

import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
import anthropic
import pandas as pd

# === Load Models ===
YOLO_PATH = Path(__file__).parent / "models" / "kern_yolo_seg" / "best.pt"

print("=" * 60)
print("ЗАГРУЗКА МОДЕЛЕЙ")
print("=" * 60)

print("[1/3] YOLO сегментация (CPU)...")
yolo_model = YOLO(str(YOLO_PATH))
yolo_model.to("cpu")
print("      OK")

print("[2/3] Qwen3-VL-8B...")
qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-8B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa"
)
qwen_processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
print("      OK")

print("[3/3] Anthropic API...")
api_client = anthropic.Anthropic()
print("      OK")
print("=" * 60)
print("ВСЕ МОДЕЛИ ГОТОВЫ")
print("=" * 60)


# === Functions ===

def run_vlm(image_pil, prompt, max_tokens=512):
    messages = [{"role": "user", "content": [{"type": "image", "image": image_pil}, {"type": "text", "text": prompt}]}]
    inputs = qwen_processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(qwen_model.device)
    inputs.pop("token_type_ids", None)
    input_len = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        generated_ids = qwen_model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return qwen_processor.decode(generated_ids[0][input_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)


def crop_to_base64(crop_array):
    img = Image.fromarray(crop_array).convert("RGB")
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
Найди: участок, номер скважины, глубину ОТ и ДО (метры), дату.
Верни JSON: {"site": "...", "well": "...", "depth_from": число, "depth_to": число, "date": "..."}
Только JSON."""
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


OBSERVATION_PROMPT = """Проанализируй этот фрагмент бурового керна. Опиши ТОЛЬКО то, что видишь.
Верни JSON:
{"цвет": "...", "зернистость": "мелкая/средняя/крупная", "структура": ["..."], "трещиноватость": "нет/слабая/умеренная/сильная", "прожилки": [{"цвет": "...", "толщина_мм": "...", "частота": "..."}], "окисление": "...", "поверхность": "...", "примечания": "..."}
Только JSON."""


LITHOLOGY_PROMPT = """Ты эксперт-геолог. Проанализируй фрагмент бурового керна.

## Наблюдения:
{observations}

## Задачи:
1. ЛИТОЛОГИЯ: тип породы, минералы, вторичные изменения
2. RQD (0-100%)
3. FF: трещин на метр

## JSON:
{{"литология": {{"тип_породы": "...", "описание": "...", "минералы": ["..."], "вторичные_изменения": ["..."]}}, "rqd": {{"значение_процент": число, "категория": "..."}}, "ff": {{"трещин_на_метр": число, "углы": ["..."], "заполнение": "..."}}, "примечания": "..."}}
Только JSON."""


LITHOLOGY_PAIRED_PROMPT = """Ты эксперт-геолог. Тебе даны ДВА фото одного и того же фрагмента бурового керна:
- Первое фото: СУХОЙ керн
- Второе фото: МОКРЫЙ керн (тот же интервал)

Мокрый керн лучше показывает: цвет породы, минеральный состав, текстуру, вторичные изменения.
Сухой керн лучше показывает: трещиноватость, структуру поверхности.

## Наблюдения (по сухому керну):
{observations}

## Задачи:
1. ЛИТОЛОГИЯ: тип породы, минералы, вторичные изменения (ИСПОЛЬЗУЙ ОБА ФОТО)
2. RQD (0-100%)
3. FF: трещин на метр

## JSON:
{{"литология": {{"тип_породы": "...", "описание": "...", "минералы": ["..."], "вторичные_изменения": ["..."]}}, "rqd": {{"значение_процент": число, "категория": "..."}}, "ff": {{"трещин_на_метр": число, "углы": ["..."], "заполнение": "..."}}, "примечания": "..."}}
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
    return {"raw": response}


def analyze_lithology(crop, obs, wet_crop=None):
    obs_text = f"- Цвет: {obs.get('цвет', '-')}\n- Зернистость: {obs.get('зернистость', '-')}\n- Трещиноватость: {obs.get('трещиноватость', '-')}\n- Прожилки: {obs.get('прожилки', '-')}\n- Окисление: {obs.get('окисление', '-')}\n- Примечания: {obs.get('примечания', '-')}"

    if wet_crop is not None:
        prompt = LITHOLOGY_PAIRED_PROMPT.format(observations=obs_text)
        dry_b64 = crop_to_base64(crop)
        wet_b64 = crop_to_base64(wet_crop)
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": dry_b64}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": wet_b64}},
            {"type": "text", "text": prompt}
        ]
    else:
        prompt = LITHOLOGY_PROMPT.format(observations=obs_text)
        img_b64 = crop_to_base64(crop)
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
            {"type": "text", "text": prompt}
        ]

    try:
        response = api_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[{"role": "user", "content": content}]
        )
        result_text = response.content[0].text
        match = re.search(r'\{[\s\S]*\}', result_text)
        if match:
            return json.loads(match.group())
    except Exception as e:
        print(f"      API ERROR: {e}")
    return {"error": "failed"}


def load_and_resize(image_path, max_size=2000):
    """Load image, apply EXIF transpose, resize if needed."""
    img_pil = Image.open(image_path)
    img_pil = ImageOps.exif_transpose(img_pil)
    image = np.array(img_pil.convert("RGB"))
    h, w = image.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        image = np.array(Image.fromarray(image).resize((int(w * scale), int(h * scale))))
    return image


def process_image(image_path, tray_number=1, confidence=0.25, wet_path=None):
    """Полная обработка одного фото ящика. wet_path — опциональный мокрый керн."""
    paired = wet_path is not None
    mode_str = " [DRY+WET]" if paired else ""
    print(f"\n{'='*60}")
    print(f"ЯЩИК {tray_number}{mode_str}: {Path(image_path).name}")
    print(f"{'='*60}")

    # Load dry image
    try:
        image = load_and_resize(image_path)
    except Exception as e:
        print(f"  ОШИБКА: не удалось открыть изображение: {e}")
        return {"tray_number": tray_number, "ocr": {}, "cores": [], "status": "error"}

    # Load wet image if paired
    wet_image = None
    if paired:
        try:
            wet_image = load_and_resize(wet_path)
            print(f"  Пара: dry {image.shape[1]}x{image.shape[0]} + wet {wet_image.shape[1]}x{wet_image.shape[0]}")
        except Exception as e:
            print(f"  ВНИМАНИЕ: мокрый керн не загружен ({e}), продолжаю только с сухим")
            wet_image = None
    else:
        print(f"  Размер: {image.shape[1]}x{image.shape[0]}")

    # 1. OCR
    print("  [1] OCR бирок...", end=" ", flush=True)
    ocr = extract_tray_info(Image.fromarray(image))
    well = ocr.get("well", "?")
    d_from = ocr.get("depth_from", 0) or 0
    d_to = ocr.get("depth_to", 0) or 0
    print(f"OK → {well}, {d_from}-{d_to} м")

    # 2. Segmentation (always on dry)
    print("  [2] Сегментация...", end=" ", flush=True)
    _, cores = segment_cores(image, confidence)
    num_cores = len(cores)
    print(f"OK → {num_cores} кернов")

    if num_cores == 0:
        print("  ВНИМАНИЕ: керны не найдены!")
        return {"tray_number": tray_number, "ocr": ocr, "cores": []}

    # Depth per core
    depth_interval = d_to - d_from
    depth_per_core = depth_interval / num_cores if depth_interval > 0 else 0

    # 3. Process each core
    cores_data = []
    for i, core in enumerate(cores):
        core_d_from = d_from + i * depth_per_core
        core_d_to = core_d_from + depth_per_core

        print(f"  [3] Керн {i+1}/{num_cores} ({core_d_from:.1f}-{core_d_to:.1f} м)")

        print(f"      Наблюдения (Qwen)...", end=" ", flush=True)
        obs = describe_core_observation(core["crop"])
        print(f"OK → цвет: {obs.get('цвет', '?')}")

        # Get wet crop using same bbox
        wet_crop = None
        if wet_image is not None:
            x1, y1, x2, y2 = core["bbox"]
            wh, ww = wet_image.shape[:2]
            dh, dw = image.shape[:2]
            # Scale bbox if wet image has different size
            sx, sy = ww / dw, wh / dh
            wx1, wy1 = int(x1 * sx), int(y1 * sy)
            wx2, wy2 = int(x2 * sx), int(y2 * sy)
            wx1, wy1 = max(0, wx1), max(0, wy1)
            wx2, wy2 = min(ww, wx2), min(wh, wy2)
            if wx2 > wx1 and wy2 > wy1:
                wet_crop = wet_image[wy1:wy2, wx1:wx2]

        label = "Литология (Claude, dry+wet)..." if wet_crop is not None else "Литология (Claude)..."
        print(f"      {label}", end=" ", flush=True)
        litho = analyze_lithology(core["crop"], obs, wet_crop=wet_crop)
        rock = litho.get("литология", {}).get("тип_породы", "?")
        rqd = litho.get("rqd", {}).get("значение_процент", "?")
        print(f"OK → {rock}, RQD: {rqd}%")

        cores_data.append({
            "number": i + 1,
            "depth_from": round(core_d_from, 2),
            "depth_to": round(core_d_to, 2),
            "observations": obs,
            "lithology": litho
        })

    print(f"  Готово! {num_cores} кернов обработано")
    return {"tray_number": tray_number, "ocr": ocr, "cores": cores_data}


def build_excel(all_trays, output_path):
    """Excel из данных всех ящиков."""
    rows = []
    for tray in all_trays:
        ocr = tray["ocr"]
        for core in tray["cores"]:
            obs = core.get("observations", {})
            litho = core.get("lithology", {})
            litho_info = litho.get("литология", {})
            rqd_info = litho.get("rqd", {})
            ff_info = litho.get("ff", {})

            # Минералы
            minerals = litho_info.get("минералы", [])
            minerals_str = "\n".join(minerals) if isinstance(minerals, list) and minerals else "-"

            # Изменения
            alterations = litho_info.get("вторичные_изменения", [])
            alterations_str = "\n".join(alterations) if isinstance(alterations, list) and alterations else "-"

            # Углы трещин
            angles = ff_info.get("углы", []) or obs.get("углы_трещин", [])
            angles_str = ", ".join(angles) if isinstance(angles, list) and angles else "-"

            # Примечания
            notes_parts = []
            if litho.get("примечания"):
                notes_parts.append(litho["примечания"])
            if obs.get("примечания"):
                notes_parts.append(obs["примечания"])
            notes_str = "\n".join(notes_parts) if notes_parts else "-"

            rows.append({
                "Участок": ocr.get("site", ""),
                "Скважина": ocr.get("well", ""),
                "Ящик от, м": ocr.get("depth_from", ""),
                "Ящик до, м": ocr.get("depth_to", ""),
                "Керн №": core["number"],
                "от, м": core["depth_from"],
                "до, м": core["depth_to"],
                "длина, м": round(core["depth_to"] - core["depth_from"], 2),
                "Порода": litho_info.get("тип_породы", "-"),
                "Описание": litho_info.get("описание", "-"),
                "Цвет": obs.get("цвет", "-"),
                "Зернистость": obs.get("зернистость", "-"),
                "Минералы": minerals_str,
                "Изменения": alterations_str,
                "Трещиноватость": obs.get("трещиноватость", "-"),
                "Углы трещин": angles_str,
                "RQD, %": rqd_info.get("значение_процент", "-"),
                "RQD категория": rqd_info.get("категория", "-"),
                "FF, тр/м": ff_info.get("трещин_на_метр", "-"),
                "Примечания": notes_str,
            })

    df = pd.DataFrame(rows)

    # Summary
    summary_rows = [
        ["СВОДНЫЙ ОТЧЕТ", ""],
        ["Всего ящиков", len(all_trays)],
        ["Всего кернов", len(rows)],
    ]
    rqd_vals = [r["RQD, %"] for r in rows if isinstance(r["RQD, %"], (int, float))]
    if rqd_vals:
        summary_rows.append(["Средний RQD, %", round(sum(rqd_vals) / len(rqd_vals), 1)])
        summary_rows.append(["Min RQD, %", min(rqd_vals)])
        summary_rows.append(["Max RQD, %", max(rqd_vals)])

    rock_counts = Counter(r["Порода"] for r in rows if r["Порода"] != "-")
    if rock_counts:
        summary_rows.append(["", ""])
        summary_rows.append(["ПОРОДЫ", ""])
        for rock, count in rock_counts.most_common():
            summary_rows.append([rock, count])

    df_summary = pd.DataFrame(summary_rows, columns=["Параметр", "Значение"])

    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Литология', index=False)
        df_summary.to_excel(writer, sheet_name='Сводка', index=False)

    return output_path


def extract_interval(filename):
    """Extract depth interval (from, to) from filename."""
    name = Path(filename).stem
    # Remove common prefixes/suffixes
    name = re.sub(r'^(ZHS_\d+_\d+_?)', '', name)
    name = re.sub(r'_(DRY|WET|UNCUT|dry|wet)', '', name)
    name = re.sub(r'^IMG_E?\d+$', '', name)  # camera names - no interval
    name = name.replace(',', '.')
    # Match interval pattern: from-to or from_to
    m = re.search(r'(\d+\.?\d*)\s*[-_]\s*(\d+\.?\d*)', name)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    return None


def match_dry_wet(dry_dir, wet_dir):
    """Match dry and wet images by depth interval. Returns list of (dry_path, wet_path)."""
    exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]

    dry_files = []
    for ext in exts:
        dry_files.extend(Path(dry_dir).glob(ext))

    wet_files = []
    for ext in exts:
        wet_files.extend(Path(wet_dir).glob(ext))

    # Build interval -> path maps
    wet_map = {}
    for wf in wet_files:
        interval = extract_interval(wf.name)
        if interval:
            wet_map[interval] = wf

    pairs = []
    unmatched = []
    for df in sorted(dry_files):
        interval = extract_interval(df.name)
        if interval and interval in wet_map:
            pairs.append((df, wet_map[interval]))
        elif interval:
            # Try fuzzy match (within 1.0m tolerance on start)
            best = None
            best_dist = 999
            for wi, wf in wet_map.items():
                dist = abs(interval[0] - wi[0]) + abs(interval[1] - wi[1])
                if dist < best_dist:
                    best_dist = dist
                    best = wf
            if best and best_dist < 3.0:
                pairs.append((df, best))
            else:
                pairs.append((df, None))
                unmatched.append(df.name)
        else:
            pairs.append((df, None))
            unmatched.append(df.name)

    if unmatched:
        print(f"  Без пары (wet): {', '.join(unmatched[:5])}{'...' if len(unmatched) > 5 else ''}")

    return pairs


def main():
    if len(sys.argv) < 2:
        print("Использование:")
        print("  python run_report.py <image.jpg>")
        print("  python run_report.py <image1.jpg> <image2.jpg> ...")
        print("  python run_report.py <directory>")
        print("  python run_report.py --paired --dry <dir> --wet <dir> [-o prefix]")
        sys.exit(1)

    # Parse flags
    args = sys.argv[1:]
    output_prefix = None
    paired_mode = False
    dry_dir = None
    wet_dir = None
    filtered_args = []
    i = 0
    while i < len(args):
        if args[i] in ("--output", "-o") and i + 1 < len(args):
            output_prefix = args[i + 1]
            i += 2
        elif args[i] == "--paired":
            paired_mode = True
            i += 1
        elif args[i] == "--dry" and i + 1 < len(args):
            dry_dir = args[i + 1]
            i += 2
        elif args[i] == "--wet" and i + 1 < len(args):
            wet_dir = args[i + 1]
            i += 2
        else:
            filtered_args.append(args[i])
            i += 1

    import shutil

    # === PAIRED MODE ===
    if paired_mode:
        # Can use --dry/--wet for single dirs, or pass well dirs as args
        # (each well dir has photo/dry/ and photo/wet/ inside)
        well_dirs = filtered_args  # well directories passed as positional args

        all_pairs = []
        if dry_dir and wet_dir:
            # Single --dry/--wet pair
            all_pairs = match_dry_wet(dry_dir, wet_dir)
        elif well_dirs:
            # Multiple well directories
            for wd in well_dirs:
                wd_path = Path(wd)
                dd = wd_path / "photo" / "dry"
                ww = wd_path / "photo" / "wet"
                if not dd.exists():
                    print(f"  ПРОПУСК: нет dry/ в {wd}")
                    continue
                if not ww.exists():
                    print(f"  ПРОПУСК: нет wet/ в {wd}")
                    continue
                print(f"\n--- Скважина: {wd_path.name} ---")
                pairs = match_dry_wet(str(dd), str(ww))
                all_pairs.extend(pairs)
                print(f"  Пар: {len(pairs)}")
        else:
            print("Для --paired нужны --dry/--wet или директории скважин")
            sys.exit(1)

        total = len(all_pairs)
        matched = sum(1 for _, w in all_pairs if w is not None)
        print(f"\n{'='*60}")
        print(f"РЕЖИМ: DRY + WET (парный анализ)")
        print(f"Всего: {total} ящиков, с парой wet: {matched}")
        print(f"{'='*60}")

        all_trays = []
        inter_name = f"report_intermediate_{output_prefix}.xlsx" if output_prefix else "report_intermediate.xlsx"
        output_path = Path(__file__).parent / inter_name

        for idx, (dry_path, wet_path) in enumerate(all_pairs):
            result = process_image(
                str(dry_path), tray_number=idx + 1,
                wet_path=str(wet_path) if wet_path else None
            )
            all_trays.append(result)

            total_cores = sum(len(t["cores"]) for t in all_trays)
            build_excel(all_trays, str(output_path))
            print(f"  >>> Excel сохранён: {output_path} ({idx+1}/{total} ящиков, {total_cores} кернов)")

        total_cores = sum(len(t["cores"]) for t in all_trays)
        prefix = f"{output_prefix}_" if output_prefix else ""
        final_name = f"report_{prefix}{total}trays_{total_cores}cores.xlsx"
        final_path = Path(__file__).parent / final_name
        shutil.copy(str(output_path), str(final_path))

        print(f"\n{'='*60}")
        print(f"ГОТОВО: {final_path}")
        print(f"Ящиков: {total}, Кернов: {total_cores}")
        print(f"{'='*60}")
        return

    # === SINGLE MODE (original) ===
    # Collect image paths
    image_paths = []
    for arg in filtered_args:
        p = Path(arg)
        if p.is_dir():
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
                image_paths.extend(sorted(p.glob(ext)))
        elif p.is_file():
            image_paths.append(p)
        else:
            print(f"Не найдено: {arg}")

    if not image_paths:
        print("Нет изображений для обработки!")
        sys.exit(1)

    print(f"\nНайдено {len(image_paths)} изображений:")
    for i, p in enumerate(image_paths):
        print(f"  {i+1}. {p.name}")

    # Process with intermediate saves
    all_trays = []
    inter_name = f"report_intermediate_{output_prefix}.xlsx" if output_prefix else "report_intermediate.xlsx"
    output_path = Path(__file__).parent / inter_name

    for idx, img_path in enumerate(image_paths):
        result = process_image(str(img_path), tray_number=idx + 1)
        all_trays.append(result)

        # Save intermediate Excel after each tray
        total_cores = sum(len(t["cores"]) for t in all_trays)
        build_excel(all_trays, str(output_path))
        print(f"  >>> Excel сохранён: {output_path} ({idx+1}/{len(image_paths)} ящиков, {total_cores} кернов)")

    # Final rename
    total_cores = sum(len(t["cores"]) for t in all_trays)
    prefix = f"{output_prefix}_" if output_prefix else ""
    final_name = f"report_{prefix}{len(image_paths)}trays_{total_cores}cores.xlsx"
    final_path = Path(__file__).parent / final_name
    shutil.copy(str(output_path), str(final_path))

    print(f"\n{'='*60}")
    print(f"ГОТОВО: {final_path}")
    print(f"Ящиков: {len(image_paths)}, Кернов: {total_cores}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
