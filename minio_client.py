"""
MinIO клиент для работы с хранилищем фотографий керна.

Структура бакета core-photos:
  core-photos/
    └── {well}/          # ZHS_009_25
        ├── dry/         # Сухой керн
        │   ├── 0.0-7.5.JPG
        │   └── ...
        └── wet/         # Мокрый керн
            ├── 0.0-7.5.JPG
            └── ...

Бакет reports:
  reports/
    └── {well}/
        └── report_{timestamp}.xlsx
"""

import io
import re
from pathlib import Path
from minio import Minio
from PIL import Image


MINIO_ENDPOINT = "localhost:9000"
MINIO_ACCESS_KEY = "tauken"
MINIO_SECRET_KEY = "tauken2025"
BUCKET_PHOTOS = "core-photos"
BUCKET_REPORTS = "reports"


def get_client() -> Minio:
    """Создать MinIO клиент."""
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False,
    )


def list_wells() -> list[str]:
    """Список всех скважин в хранилище."""
    client = get_client()
    wells = set()
    for obj in client.list_objects(BUCKET_PHOTOS, recursive=False):
        name = obj.object_name.strip("/")
        if name:
            wells.add(name)
    return sorted(wells)


def list_photos(well: str, photo_type: str = "dry") -> list[str]:
    """Список фото для скважины (dry или wet).

    Returns: список имён файлов (например ['0.0-7.5.JPG', '7.5-15.2.JPG'])
    """
    client = get_client()
    prefix = f"{well}/{photo_type}/"
    files = []
    for obj in client.list_objects(BUCKET_PHOTOS, prefix=prefix):
        filename = obj.object_name.split("/")[-1]
        if filename:
            files.append(filename)
    return sorted(files, key=_sort_by_interval)


def _sort_by_interval(filename: str) -> float:
    """Сортировка по начальной глубине интервала."""
    match = re.search(r"(\d+[\.,]\d+|\d+)", filename)
    if match:
        return float(match.group(1).replace(",", "."))
    return 0.0


def get_photo(well: str, filename: str, photo_type: str = "dry") -> Image.Image:
    """Загрузить фото из MinIO как PIL Image."""
    client = get_client()
    obj_path = f"{well}/{photo_type}/{filename}"
    response = client.get_object(BUCKET_PHOTOS, obj_path)
    data = response.read()
    response.close()
    response.release_conn()
    return Image.open(io.BytesIO(data))


def get_photo_bytes(well: str, filename: str, photo_type: str = "dry") -> bytes:
    """Загрузить фото как bytes."""
    client = get_client()
    obj_path = f"{well}/{photo_type}/{filename}"
    response = client.get_object(BUCKET_PHOTOS, obj_path)
    data = response.read()
    response.close()
    response.release_conn()
    return data


def get_paired_photos(well: str, dry_filename: str, wet_filename: str | None = None) -> tuple[Image.Image, Image.Image | None]:
    """Загрузить пару dry + wet фото.

    Returns: (dry_image, wet_image или None если wet нет)
    """
    dry_img = get_photo(well, dry_filename, "dry")
    wet_img = None
    if wet_filename:
        try:
            wet_img = get_photo(well, wet_filename, "wet")
        except Exception:
            pass
    return dry_img, wet_img


def _interval_key(filename: str) -> tuple[float, float]:
    """Ключ интервала для сопоставления dry↔wet."""
    return _parse_interval(filename)


def match_dry_wet(well: str) -> list[dict]:
    """Сопоставить dry и wet фото для скважины по интервалу.

    Матчинг по интервалу (от-до), а не по имени файла,
    т.к. имена могут различаться: *_DRY.jpeg vs *_WET.jpeg

    Returns: [{
        'dry_file': '0.0-7.5.JPG',
        'wet_file': '0.0-7.5.JPG' | None,
        'interval_from': 0.0,
        'interval_to': 7.5,
    }, ...]
    """
    dry_files = list_photos(well, "dry")
    wet_files = list_photos(well, "wet")

    # Индексируем wet по интервалу
    wet_by_interval = {}
    for f in wet_files:
        key = _interval_key(f)
        wet_by_interval[key] = f

    pairs = []
    for f in sorted(dry_files, key=_sort_by_interval):
        interval = _parse_interval(f)
        wet_match = wet_by_interval.get(interval)
        pairs.append({
            "dry_file": f,
            "wet_file": wet_match,
            "interval_from": interval[0],
            "interval_to": interval[1],
        })
    return pairs


def _parse_interval(filename: str) -> tuple[float, float]:
    """Извлечь интервал из имени файла.

    Поддерживает форматы:
    - 0.0-7.5.JPG
    - ZHS_009_25_0,0-7,5_DRY.jpeg
    """
    stem = Path(filename).stem
    # Убираем суффиксы _DRY/_WET
    stem = re.sub(r"_(DRY|WET|CUT)$", "", stem, flags=re.IGNORECASE)
    # Убираем префикс скважины (ZHS_009_25_)
    stem = re.sub(r"^ZHS_\d+_\d+_", "", stem)
    # Заменяем запятые на точки
    stem = stem.replace(",", ".")

    match = re.search(r"(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)", stem)
    if match:
        return float(match.group(1)), float(match.group(2))
    return 0.0, 0.0


def upload_report(well: str, filepath: str, report_name: str | None = None):
    """Загрузить отчёт Excel в MinIO."""
    client = get_client()
    if report_name is None:
        report_name = Path(filepath).name
    obj_path = f"{well}/{report_name}"
    client.fput_object(BUCKET_REPORTS, obj_path, filepath)
    return obj_path


def upload_photo(well: str, filepath: str, photo_type: str = "dry"):
    """Загрузить фото в MinIO."""
    client = get_client()
    filename = Path(filepath).name
    obj_path = f"{well}/{photo_type}/{filename}"
    client.fput_object(BUCKET_PHOTOS, obj_path, filepath)
    return obj_path


# ============== Итератор для пайплайна ==============

def iter_tray_pairs(well: str):
    """Итератор по ящикам скважины — отдаёт пары (dry, wet) по порядку глубины.

    Yields: {
        'well': 'ZHS_009_25',
        'dry_file': '0.0-7.5.JPG',
        'wet_file': '0.0-7.5_WET.jpeg' | None,
        'interval_from': 0.0,
        'interval_to': 7.5,
        'dry_image': PIL.Image,
        'wet_image': PIL.Image | None,
    }
    """
    pairs = match_dry_wet(well)
    for p in pairs:
        dry_img, wet_img = get_paired_photos(well, p["dry_file"], p["wet_file"])
        yield {
            "well": well,
            "dry_file": p["dry_file"],
            "wet_file": p["wet_file"],
            "interval_from": p["interval_from"],
            "interval_to": p["interval_to"],
            "dry_image": dry_img,
            "wet_image": wet_img,
        }


if __name__ == "__main__":
    # Quick test
    print("Wells:", list_wells()[:5], "...")
    wells = list_wells()
    if wells:
        w = "ZHS_009_25"
        print(f"\nWell: {w}")
        pairs = match_dry_wet(w)
        print(f"  Trays: {len(pairs)}")
        for p in pairs[:5]:
            wet = p["wet_file"] or "—"
            print(f"  DRY: {p['dry_file']:40s}  WET: {wet:40s}  {p['interval_from']:.1f}-{p['interval_to']:.1f}m")
