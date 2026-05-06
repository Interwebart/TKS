#!/usr/bin/env python3
"""Генерация документа с описанием системы анализа керна."""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn

doc = Document()

# === Стили ===
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.line_spacing = 1.15

for level in range(1, 4):
    hs = doc.styles[f'Heading {level}']
    hs.font.name = 'Calibri'
    hs.font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)

# === Титульная ===
doc.add_paragraph()
doc.add_paragraph()
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('СИСТЕМА АВТОМАТИЗИРОВАННОГО\nАНАЛИЗА БУРОВОГО КЕРНА')
run.font.size = Pt(24)
run.font.bold = True
run.font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('Ансамбль моделей машинного обучения\nдля литологического описания и геотехнической оценки')
run.font.size = Pt(14)
run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

doc.add_paragraph()
doc.add_paragraph()

info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = info.add_run('Месторождение Жосабай\nКазахстан, 2025')
run.font.size = Pt(12)
run.font.italic = True

doc.add_page_break()

# === 1. Введение ===
doc.add_heading('1. Назначение системы', level=1)
doc.add_paragraph(
    'Система предназначена для автоматизированного анализа фотографий бурового керна '
    'с получением структурированных литологических описаний и геотехнических параметров. '
    'Система заменяет ручное описание керна геологом, обеспечивая стандартизированный '
    'и воспроизводимый результат.'
)

doc.add_heading('Решаемые задачи:', level=3)
tasks = [
    'Автоматическое распознавание и сегментация фрагментов керна на фотографии',
    'Классификация типа горной породы (35 классов)',
    'Детекция и количественная оценка трещиноватости',
    'Генерация детальных литологических описаний',
    'Расчёт геотехнических параметров (RQD, TCR, FF)',
    'Формирование структурированных отчётов в формате Excel',
]
for t in tasks:
    doc.add_paragraph(t, style='List Bullet')

doc.add_heading('Входные данные:', level=3)
doc.add_paragraph(
    'Фотографии ящиков с буровым керном в двух состояниях: сухой (dry) и мокрый (wet). '
    'Мокрый керн обеспечивает лучшую видимость минерального состава и текстуры, '
    'сухой — трещиноватости и структуры поверхности. Система поддерживает парный анализ '
    'обоих состояний для максимальной точности.'
)

# === 2. Архитектура ===
doc.add_page_break()
doc.add_heading('2. Архитектура системы', level=1)

doc.add_paragraph(
    'Система построена на принципе ансамбля специализированных моделей, '
    'где каждая модель решает свою задачу, а результаты объединяются '
    'в итоговый структурированный отчёт.'
)

doc.add_heading('2.1. Состав ансамбля моделей', level=2)

# Таблица моделей
table = doc.add_table(rows=5, cols=4)
table.style = 'Medium Shading 1 Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER

headers = ['Модель', 'Архитектура', 'Задача', 'Обучение']
for i, h in enumerate(headers):
    table.rows[0].cells[i].text = h

models = [
    ['Сегментация керна', 'YOLOv11 Instance Segmentation', 'Детекция фрагментов керна и трещин на фотографии', 'Дообучена на размеченных данных Жосабай (~500 изображений)'],
    ['Классификатор пород', 'YOLOv11 Classification', 'Определение типа горной породы (35 классов)', 'Дообучена на каталоге пород месторождения'],
    ['VLM общего назначения', 'Qwen3-VL-8B', 'OCR бирок, визуальные наблюдения (цвет, зернистость, структура)', 'Предобученная модель (zero-shot)'],
    ['VLM эксперт-литолог', 'Qwen3-VL (fine-tuned)', 'Детальное литологическое описание, минералы, вторичные изменения', 'Дообучена на экспертных описаниях геологов Жосабай'],
]
for i, row_data in enumerate(models):
    for j, val in enumerate(row_data):
        table.rows[i + 1].cells[j].text = val

# Размер шрифта в таблице
for row in table.rows:
    for cell in row.cells:
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(9)

doc.add_paragraph()

# === 2.2 Схема воркфлоу ===
doc.add_heading('2.2. Конвейер обработки', level=2)

doc.add_paragraph(
    'Обработка каждого ящика с керном проходит следующие этапы:'
)

# Визуальная схема в виде таблицы-блок-схемы
flow = doc.add_table(rows=11, cols=3)
flow.alignment = WD_TABLE_ALIGNMENT.CENTER

flow_data = [
    ('', 'ВХОД: Фото ящика (dry + wet)', ''),
    ('', '↓', ''),
    ('Этап 1', 'VLM общего назначения → OCR бирок', 'Скважина, глубина от/до, дата'),
    ('', '↓', ''),
    ('Этап 2', 'YOLO Segmentation → Детекция кернов', 'Bbox каждого фрагмента'),
    ('', '↓  (для каждого фрагмента)', ''),
    ('Этап 3', 'YOLO Classification → Тип породы', 'Top-5 классов с вероятностями'),
    ('', '↓', ''),
    ('Этап 4', 'VLM общего назначения → Наблюдения', 'Цвет, зернистость, прожилки'),
    ('', '↓', ''),
    ('Этап 5', 'VLM эксперт → Литология (dry+wet)', 'Порода, минералы, RQD, FF'),
]
for i, (c1, c2, c3) in enumerate(flow_data):
    flow.rows[i].cells[0].text = c1
    flow.rows[i].cells[1].text = c2
    flow.rows[i].cells[2].text = c3
    for cell in flow.rows[i].cells:
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.size = Pt(9)
                if c1 and cell == flow.rows[i].cells[0]:
                    run.font.bold = True
                    run.font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)

doc.add_paragraph()

doc.add_paragraph(
    'Результат обработки: структурированный Excel-отчёт с информацией по каждому '
    'фрагменту керна, включая тип породы, минеральный состав, вторичные изменения, '
    'трещиноватость и геотехнические параметры.'
)

# === 3. Описание моделей ===
doc.add_page_break()
doc.add_heading('3. Описание моделей', level=1)

# 3.1
doc.add_heading('3.1. Модель сегментации (YOLO Instance Segmentation)', level=2)
doc.add_paragraph(
    'Кастомная модель на базе YOLOv11, обученная на размеченном датасете фотографий '
    'ящиков с керном месторождения Жосабай. Модель детектирует два класса объектов:'
)
doc.add_paragraph('core (0) — фрагмент керна', style='List Bullet')
doc.add_paragraph('crack (1) — трещина', style='List Bullet')
doc.add_paragraph(
    'Для каждого детектированного фрагмента модель возвращает bounding box и маску '
    'сегментации, что позволяет точно выделить каждый кусок керна для последующего '
    'анализа. Фрагменты автоматически упорядочиваются сверху вниз по позиции в ящике.'
)

# 3.2
doc.add_heading('3.2. Классификатор горных пород (YOLO Classification)', level=2)
doc.add_paragraph(
    'Модель классификации на базе YOLOv11, обученная на каталоге из 35 типов горных '
    'пород, характерных для месторождения. Для каждого фрагмента керна модель '
    'возвращает Top-5 наиболее вероятных типов породы с процентом уверенности.'
)
doc.add_paragraph('Классы пород включают:', style='List Bullet')

rocks = [
    'Магматические: гранит, гранодиорит, диорит, габбро, базальт, андезит, дацит',
    'Ультраосновные: перидотит, дунит, пироксенит, серпентинит, верлит, гарцбургит',
    'Метаморфические: амфиболит, биотитовый гнейс, кальцифир',
    'Другие: альбитит, карбонатит, монцонит, тоналит, плагиогранит и др.',
]
for r in rocks:
    doc.add_paragraph(r, style='List Bullet 2')

# 3.3
doc.add_heading('3.3. VLM общего назначения (Qwen3-VL-8B)', level=2)
doc.add_paragraph(
    'Мультимодальная модель Qwen3-VL-8B используется в двух режимах:'
)
doc.add_paragraph(
    'OCR бирок — считывание информации с этикеток на ящике: участок, номер скважины, '
    'глубина от/до, дата. Результат возвращается в формате JSON.',
    style='List Bullet'
)
doc.add_paragraph(
    'Визуальные наблюдения — для каждого фрагмента керна модель описывает '
    'наблюдаемые характеристики: цвет, зернистость, структуру поверхности, '
    'наличие и характер прожилок, окисление, трещиноватость.',
    style='List Bullet'
)

# 3.4
doc.add_heading('3.4. VLM эксперт-литолог (Qwen3-VL fine-tuned)', level=2)
doc.add_paragraph(
    'Дообученная версия Qwen3-VL, специализированная на литологическом описании '
    'керна месторождения Жосабай. Модель обучена на парах «фото керна → экспертное '
    'описание геолога» и генерирует профессиональные литологические описания.'
)

doc.add_paragraph('Модель определяет:', style='List Bullet')

expert_items = [
    'Тип породы и подробное описание',
    'Минеральный состав (основные и акцессорные минералы)',
    'Вторичные изменения (серицитизация, хлоритизация, эпидотизация и др.)',
    'RQD (Rock Quality Designation) — показатель качества породного массива (0–100%)',
    'FF (Fracture Frequency) — частота трещин на погонный метр',
    'Углы трещин относительно оси керна',
    'Характер заполнения трещин',
]
for item in expert_items:
    doc.add_paragraph(item, style='List Bullet 2')

doc.add_heading('Парный анализ (dry + wet):', level=3)
doc.add_paragraph(
    'Ключевая особенность системы — одновременный анализ фотографий сухого и мокрого '
    'керна одного интервала. Сегментация проводится по сухому керну (лучше видны '
    'трещины), а для литологического описания модели передаются оба изображения. '
    'Мокрый керн обеспечивает более точное определение минерального состава, '
    'цвета и вторичных изменений.'
)

# === 4. Выходные данные ===
doc.add_page_break()
doc.add_heading('4. Выходные данные', level=1)

doc.add_heading('4.1. Структура Excel-отчёта', level=2)
doc.add_paragraph(
    'Система формирует Excel-файл с двумя листами:'
)

doc.add_heading('Лист «Литология» — столбцы:', level=3)
cols = [
    ('Участок', 'Название участка (OCR)'),
    ('Скважина', 'Номер скважины (OCR)'),
    ('Ящик от/до, м', 'Интервал глубин ящика'),
    ('Керн №', 'Порядковый номер фрагмента в ящике'),
    ('от/до, м', 'Расчётный интервал глубин фрагмента'),
    ('длина, м', 'Длина фрагмента'),
    ('Порода', 'Определённый тип горной породы'),
    ('Описание', 'Детальное литологическое описание'),
    ('Цвет', 'Цвет породы'),
    ('Зернистость', 'Мелкая / средняя / крупная'),
    ('Минералы', 'Список определённых минералов'),
    ('Изменения', 'Вторичные изменения'),
    ('Трещиноватость', 'Нет / слабая / умеренная / сильная'),
    ('Углы трещин', 'Углы трещин к оси керна'),
    ('RQD, %', 'Rock Quality Designation'),
    ('RQD категория', 'Очень плохой / плохой / удовл. / хороший / отличный'),
    ('FF, тр/м', 'Частота трещин на погонный метр'),
    ('Примечания', 'Дополнительные наблюдения'),
]

col_table = doc.add_table(rows=len(cols) + 1, cols=2)
col_table.style = 'Light List Accent 1'
col_table.rows[0].cells[0].text = 'Столбец'
col_table.rows[0].cells[1].text = 'Описание'
for i, (name, desc) in enumerate(cols):
    col_table.rows[i + 1].cells[0].text = name
    col_table.rows[i + 1].cells[1].text = desc

for row in col_table.rows:
    for cell in row.cells:
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.size = Pt(9)

doc.add_paragraph()
doc.add_heading('Лист «Сводка»:', level=3)
doc.add_paragraph('Агрегированная статистика: количество ящиков и кернов, '
                  'средний/мин/макс RQD, распределение типов пород.', style='List Bullet')

# === 5. Масштабирование ===
doc.add_heading('5. Масштабирование и производительность', level=1)
doc.add_paragraph(
    'Система поддерживает параллельную обработку на нескольких GPU. '
    'В текущей конфигурации используются два сервера с GPU NVIDIA RTX 5090 (32 ГБ). '
    'Модель сегментации YOLO работает на CPU (малый размер модели), '
    'VLM модели загружаются на GPU.'
)

perf_table = doc.add_table(rows=4, cols=2)
perf_table.style = 'Light List Accent 1'
perf_data = [
    ('Параметр', 'Значение'),
    ('Время обработки 1 ящика', '~5–8 минут'),
    ('Параллельных потоков', 'до 6 (по числу свободных GPU)'),
    ('Пропускная способность', '~50–70 ящиков/час (при 6 GPU)'),
]
for i, (k, v) in enumerate(perf_data):
    perf_table.rows[i].cells[0].text = k
    perf_table.rows[i].cells[1].text = v

doc.add_paragraph()

# === 6. Результаты ===
doc.add_heading('6. Результаты обработки', level=1)
doc.add_paragraph(
    'По месторождению Жосабай обработано:'
)

res_table = doc.add_table(rows=5, cols=2)
res_table.style = 'Light List Accent 1'
res_data = [
    ('Параметр', 'Значение'),
    ('Скважин', '29'),
    ('Ящиков (dry+wet, парный анализ)', '562'),
    ('Фрагментов керна', '4 389'),
    ('Режим', 'Парный анализ сухого и мокрого керна'),
]
for i, (k, v) in enumerate(res_data):
    res_table.rows[i].cells[0].text = k
    res_table.rows[i].cells[1].text = v

# === Сохранение ===
output_path = '/home/dastrix/workspace/tauken/rlvr/docs/system_description.docx'
doc.save(output_path)
print(f'Сохранено: {output_path}')
