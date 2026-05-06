#!/usr/bin/env python3
"""Generate Core AI presentation for KMG from BTS Digital template."""

from pptx import Presentation
from pptx.util import Pt, Emu, Inches
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

TEMPLATE = "/home/dastrix/workspace/tauken/rlvr/docs/BTS Digital - шаблон презентации.pptx"
OUTPUT = "/home/dastrix/workspace/tauken/rlvr/docs/Core_AI_KMG_Presentation.pptx"

# Brand colors
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NEAR_WHITE = RGBColor(0xF5, 0xF5, 0xF5)
DARK = RGBColor(0x1E, 0x1E, 0x2E)
TEXT_DARK = RGBColor(0x2D, 0x2D, 0x3D)
TEXT_SECONDARY = RGBColor(0x5A, 0x5A, 0x6E)
ACCENT_BLUE = RGBColor(0x00, 0x7A, 0xCC)
ACCENT_LIGHT = RGBColor(0xE8, 0xF4, 0xFD)
DIVIDER = RGBColor(0xDD, 0xDD, 0xDD)
FOOTER_GRAY = RGBColor(0xAA, 0xAA, 0xAA)

# Slide dimensions (from template: 13.33 x 7.5 inches)
SW = 12192000  # slide width EMU
SH = 6858000   # slide height EMU


def add_text_run(paragraph, text, size=14, bold=False, color=TEXT_DARK):
    """Add a formatted run to a paragraph."""
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = "Segoe UI"
    return run


def make_content_slide(prs, title, items):
    """Create a clean content slide with accent bar, title, and bullet items."""
    slide = prs.slides.add_slide(prs.slide_layouts[2])  # BLANK layout

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Emu(80000))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_BLUE
    bar.line.fill.background()

    # Title
    title_box = slide.shapes.add_textbox(Emu(700000), Emu(250000), Emu(10800000), Emu(650000))
    title_box.text_frame.word_wrap = True
    p = title_box.text_frame.paragraphs[0]
    add_text_run(p, title, size=26, bold=True, color=DARK)

    # Divider line under title
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Emu(700000), Emu(900000), Emu(10800000), Emu(18000)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT_BLUE
    line.line.fill.background()

    # Content area
    content_box = slide.shapes.add_textbox(Emu(700000), Emu(1050000), Emu(10800000), Emu(5200000))
    tf = content_box.text_frame
    tf.word_wrap = True

    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        p.alignment = PP_ALIGN.LEFT

        if item == "":
            add_text_run(p, " ", size=8, color=TEXT_DARK)
        elif item.startswith("##"):
            # Sub-header
            add_text_run(p, item[2:].strip(), size=16, bold=True, color=ACCENT_BLUE)
            p.space_before = Pt(8)
        elif item.startswith("  "):
            # Indented bullet
            add_text_run(p, "    \u2022  " + item.strip(), size=13, color=TEXT_SECONDARY)
        else:
            # Normal bullet
            add_text_run(p, "\u2022  " + item, size=14, color=TEXT_DARK)

    # Footer
    footer_box = slide.shapes.add_textbox(Emu(700000), Emu(6500000), Emu(10800000), Emu(250000))
    fp = footer_box.text_frame.paragraphs[0]
    add_text_run(fp, "BTS Digital  |  Core AI  |  Confidential", size=8, color=FOOTER_GRAY)

    return slide


def delete_slide(prs, index):
    """Delete a slide by index."""
    rId = prs.slides._sldIdLst[index].get(
        '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
    )
    prs.part.drop_rel(rId)
    del prs.slides._sldIdLst[index]


def main():
    prs = Presentation(TEMPLATE)

    # === Clean up: delete all template slides except #1 (title) ===
    # Delete in reverse: indices 3, 2, 1
    for idx in [3, 2, 1]:
        delete_slide(prs, idx)

    # === Modify title slide ===
    slide1 = prs.slides[0]
    for shape in slide1.shapes:
        if shape.has_text_frame and "Тема презентации" in shape.text_frame.text:
            tf = shape.text_frame
            tf.clear()
            p1 = tf.paragraphs[0]
            add_text_run(p1, "Core AI", size=42, bold=True, color=WHITE)
            p2 = tf.add_paragraph()
            add_text_run(p2, "Автоматизация геологической\nдокументации керна", size=20, color=WHITE)
            p2.space_before = Pt(12)
            p3 = tf.add_paragraph()
            add_text_run(p3, "для АО НК «КазМунайГаз»", size=16, color=RGBColor(0xBB, 0xBB, 0xBB))
            p3.space_before = Pt(16)
            p4 = tf.add_paragraph()
            add_text_run(p4, "BTS Digital", size=13, color=RGBColor(0x99, 0x99, 0x99))
            p4.space_before = Pt(8)

    # === SLIDE 2: Проблема и решение ===
    make_content_slide(prs,
        "Проблема и решение",
        [
            "##Проблема",
            "Геологическая документация керна — ручной, субъективный, медленный процесс",
            "  Геолог описывает каждый интервал визуально: литотип, текстура, изменения, трещины",
            "  Один и тот же керн — разные описания у разных специалистов",
            "  Десятки скважин x сотни метров = тысячи интервалов вручную",
            "",
            "##Решение: Core AI",
            "AI-платформа: фото керна → сегментация → метрики + литологическое описание",
            "  Компьютерное зрение: SAM2, YOLOv8 — сегментация и измерение кусков",
            "  Дообученная VLM (Qwen3-VL-8B) — генерация описаний на русском",
            "  Расчёт RQD, TCR, SCR, трещиноватость автоматически по фото",
            "  Экспорт в Excel / PDF / JSON",
            "",
            "##Апробация: м-е Жосабай — 25+ скважин, 1664 интервала",
        ]
    )

    # === SLIDE 3: Конвейер обработки ===
    make_content_slide(prs,
        "Конвейер обработки",
        [
            "##1. Загрузка фото  →  2. Детекция ящика (YOLOv8 / OpenCV)",
            "",
            "##3. Сегментация кусков керна",
            "  Обнаружение рядов → SAM2 сегментация → Watershed разделение кусков",
            "  Масштаб: ширина ящика = 1000 мм → точные измерения в мм",
            "",
            "##4. Геотехнические расчёты",
            "  RQD — доля кусков > 100 мм (качество породы, 0–100%)",
            "  TCR — общий выход керна | SCR — выход монолитного керна",
            "  FF — частота трещин на 1 п.м. + углы трещин к оси керна (0–90°)",
            "",
            "##5. Литологическое описание (VLM)",
            "  Дообученная Qwen3-VL-8B генерирует описание по фото интервала",
            "",
            "##6. Отчёт → Excel / PDF / JSON",
        ]
    )

    # === SLIDE 4: Killer Feature — Посттренинг VLM ===
    make_content_slide(prs,
        "Посттренинг VLM: от общей модели к геологу-эксперту",
        [
            "##Почему стандартные VLM не работают",
            "GPT-4o, Gemini, Qwen — не знают литотипы, текстуры, геологическую терминологию на русском",
            "Галлюцинируют минерализацию, путают андезит с гранитом, не считают трещины",
            "",
            "##Наш подход: двухэтапный посттренинг",
            "",
            "##Этап 1 — SFT (Supervised Fine-Tuning)",
            "  1664 пары [фото керна + эталонное описание геолога] из м-я Жосабай",
            "  Qwen3-VL-8B + LoRA (rank=16, alpha=32) → модель учит терминологию и формат",
            "",
            "##Этап 2 — RLVR (Reinforcement Learning from Verifiable Rewards)",
            "  Модель генерирует описание → Claude Sonnet 4 оценивает как судья-геолог",
            "  Reward = сумма 5 критериев (по 20 баллов каждый, итого 0–100)",
            "  RL-оптимизация через GRPO (prime-rl) → модель учится не галлюцинировать",
        ]
    )

    # === SLIDE 5: Рубрика судьи — детали RLVR ===
    make_content_slide(prs,
        "Рубрика оценки: 5 критериев качества",
        [
            "##Литотип и цвет (20 баллов)",
            "  Правильное определение породы — критично: неверный литотип = 0 за весь критерий",
            "",
            "##Текстура и структура (20 баллов)",
            "  Порфировая структура, размер вкрапленников, массивная/слоистая текстура",
            "",
            "##Вторичные изменения (20 баллов)",
            "  Прожилки, минералы изменения, углы прожилков к оси керна",
            "",
            "##Трещиноватость (20 баллов)",
            "  Плотность трещин на 1 п.м., углы трещин, характер (открытые/залеченные)",
            "",
            "##Минерализация и контакты (20 баллов)",
            "  КРИТИЧНО: если минерализации нет в эталоне, а модель её выдумала → 0 баллов",
            "  Антигаллюцинационный механизм: RL штрафует за выдуманную минерализацию",
        ]
    )

    # === SLIDE 6: Почему RLVR — это killer feature ===
    make_content_slide(prs,
        "Почему посттренинг VLM — это ключевое преимущество",
        [
            "##Проблема SFT-only моделей",
            "  SFT учит формат, но модель всё ещё галлюцинирует и не понимает «чего не говорить»",
            "  Нет механизма штрафа за ошибки — модель просто повторяет паттерны",
            "",
            "##Что даёт RLVR поверх SFT",
            "  Модель учится НЕ галлюцинировать (штраф за выдуманную минерализацию)",
            "  Учится выбирать правильный литотип с большей уверенностью",
            "  Описания становятся точнее и ближе к стилю конкретного месторождения",
            "",
            "##Непрерывное улучшение",
            "  Обратная связь от геологов → обновление датасета → повторный RLVR-цикл",
            "  Каждая новая скважина делает модель точнее для данного месторождения",
            "  Адаптация к новым месторождениям: переобучение за часы, не месяцы",
            "",
            "##Результат: модель с точностью геолога, скоростью машины, без субъективности",
        ]
    )

    # === SLIDE 7: Технологический стек ===
    make_content_slide(prs,
        "Технологический стек",
        [
            "##Компьютерное зрение",
            "  SAM2 — сегментация кусков | YOLOv8 — детекция ящиков | OpenCV — обработка",
            "",
            "##VLM и посттренинг",
            "  Qwen3-VL-8B (base) → SFT + RLVR → специализированная модель-геолог",
            "  Классификатор горных пород: 35 типов (осадочные, магматические, метаморфические)",
            "  Claude Sonnet 4 — модель-судья | Verifiers + prime-rl — RL-фреймворк",
            "",
            "##Веб-платформа",
            "  Backend: FastAPI + vLLM (GPU-инференс) + MinIO (S3-хранилище)",
            "  Frontend: React + Vite + TailwindCSS",
            "  Docker Compose | Multi-GPU | Локальное развёртывание",
            "",
            "##Инфраструктура: PyTorch + CUDA, LoRA, bfloat16, async/await",
        ]
    )

    # === SLIDE 8: Веб-приложение ===
    make_content_slide(prs,
        "Веб-приложение Core AI",
        [
            "##Для геолога",
            "  Загрузка фото керновых ящиков → результат за секунды",
            "  Визуализация сегментации с аннотациями (номера кусков, трещины)",
            "  Просмотр и ручная корректировка литологических описаний",
            "  Экспорт: Excel-отчёт по скважине, PDF, JSON для интеграции",
            "",
            "##Для компании",
            "  REST API — встраивание в существующие геологические workflow",
            "  Батчевая обработка: целая скважина за один запуск",
            "  Локальное развёртывание на GPU-серверах заказчика",
            "  Данные не покидают периметр инфраструктуры",
            "",
            "##Обратная связь",
            "  Корректировки геологов автоматически собираются для дообучения модели",
        ]
    )

    # === SLIDE 9: Результаты и план ===
    make_content_slide(prs,
        "Результаты и roadmap",
        [
            "##Текущие результаты (м-е Жосабай)",
            "  25+ скважин обработано | 1664 интервала в датасете",
            "  Автоматический расчёт RQD, TCR, SCR, FF по фотографиям",
            "  Литологические описания на русском — уровень junior-геолога",
            "  Веб-интерфейс с экспортом в Excel",
            "",
            "##Ближайший roadmap",
            "  Классификатор рыхлых / глинистых / твёрдых пород (исключить ложные метрики)",
            "  Агрегация описаний по литологическим интервалам (не по ячейкам)",
            "  Расчёт метрик по буровым рейсам (от бирки до бирки)",
            "  Следующий цикл RLVR на обратной связи геологов КМГ → уровень senior-геолога",
            "",
            "##Масштабирование",
            "  Адаптация на новые месторождения КМГ за 1–2 недели переобучения",
        ]
    )

    # === SLIDE 10: Ключевые преимущества ===
    make_content_slide(prs,
        "Ключевые преимущества Core AI",
        [
            "##Скорость",
            "  Кернового ящик: секунды вместо часов | Скважина целиком: минуты вместо дней",
            "",
            "##Посттренинг VLM (RLVR) — главное отличие",
            "  Не просто «GPT смотрит на фото» — модель дообучена на реальных данных КМГ",
            "  RL с моделью-судьёй → антигаллюцинация, точная терминология, русский язык",
            "  Непрерывное улучшение на обратной связи геологов",
            "",
            "##Стандартизация и объективность",
            "  Единый формат описаний | Нет субъективности | Воспроизводимые результаты",
            "",
            "##Безопасность",
            "  On-premise развёртывание | Данные остаются в инфраструктуре заказчика",
        ]
    )

    # === SLIDE 11: Спасибо ===
    slide_end = prs.slides.add_slide(prs.slide_layouts[2])  # BLANK

    # Accent bar
    bar = slide_end.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Emu(80000))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_BLUE
    bar.line.fill.background()

    # Main text
    box = slide_end.shapes.add_textbox(Emu(0), Emu(2200000), Emu(SW), Emu(1500000))
    tf = box.text_frame
    tf.word_wrap = True

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    add_text_run(p1, "Спасибо за внимание!", size=36, bold=True, color=DARK)

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(24)
    add_text_run(p2, "Core AI — автоматизация геологической документации", size=16, color=TEXT_SECONDARY)

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = Pt(20)
    add_text_run(p3, "BTS Digital", size=14, color=FOOTER_GRAY)

    prs.save(OUTPUT)
    print(f"Saved: {OUTPUT}")
    print(f"Slides: {len(prs.slides)}")


if __name__ == "__main__":
    main()
