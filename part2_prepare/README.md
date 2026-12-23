# Часть 2. Подготовка данных

Из корня проекта:

python -m part2_prepare.app.cli prepare --path data/input/images --ext png --size 64 --output data/output/images.npy

python -m part2_prepare.app.cli prepare --path data/input/tables --ext csv --output data/output/tables.npy

python -m part2_prepare.app.cli doctor

Изображения приводятся к единому квадратному размеру, RGB, float32 и диапазону [0,1].
У числовых CSV с одинаковыми заголовками масштабирование min-max выполняется по столбцам.
Не смешивайте изображения и таблицы в одном массиве. NN_DATA, NN_OUTPUT, NN_LOG_LEVEL
задают настройки по умолчанию, CLI имеет преимущество. Для --log-level укажите параметр до команды.
