# Основы нейронных сетей

Проект по реализации нейросетевых алгоритмов, подготовке данных и параллельной обработке изображений на Python.

## Структура проекта

- part1_mlp - многослойный перцептрон на NumPy.
- part2_prepare - подготовка и нормализация данных.
- part3_parallel - параллельная аугментация изображений.
- data - тестовые наборы данных.
- tests - автоматические тесты.

## Установка зависимостей

    python -m pip install -r requirements.txt

## Часть 1. Многослойный перцептрон

Реализованы прямое и обратное распространение ошибки, обучение мини-батчами, функции активации ReLU и sigmoid, сохранение и загрузка весов.

Запуск интерактивного меню:

    python -m part1_mlp.app.main

Демонстрационный запуск:

    python demo_part1.py

## Часть 2. Подготовка данных

Реализованы рекурсивный поиск файлов, нормализация изображений и CSV-таблиц, сохранение массивов NumPy и проверка окружения.

    python -m part2_prepare.app.cli prepare --path data/input/images --ext png --size 64 --output data/output/images.npy

    python -m part2_prepare.app.cli prepare --path data/input/tables --ext csv --output data/output/tables.npy

    python -m part2_prepare.app.cli doctor

## Часть 3. Параллельная обработка данных

Реализована архитектура producer-consumer с потоками, очередями и пулом процессов. Результаты последовательной и параллельной обработки сравниваются автоматически.

    python -m part3_parallel.app.performance --path data/input/images --readers 3 --workers 2 --size 96

## Тестирование

    python -m unittest discover -s tests -v

Используемые технологии: Python, NumPy, Pillow, threading, multiprocessing, argparse, Git.
