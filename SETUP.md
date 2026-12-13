# Установка и запуск

Все команды выполняются из корня проекта. Обучение и инференс проверены на Python 3.12, torch 2.6.0 (CUDA 12.4), transformers 4.49.0 и одной GPU A100 80 ГБ.

## 0. Настроить среду

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Если `python3 -m venv` не работает из-за отсутствия `ensurepip`:

```bash
python3 -m pip install --target .bootstrap virtualenv
PYTHONPATH=.bootstrap python3 -m virtualenv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Данные Авито положить в `data/`: `train.csv`, `val.csv`, `test.csv`. В репозитории их нет, это архив из условия задачи.

## 1. Сделать eval по готовому чекпоинту

Чекпоинт финальной модели лежит в [Releases](https://github.com/HermanDp45/marketplace-price-ner/releases) - в репозиторий он не входит, у GitHub лимит 100 МБ на файл. Скачать и распаковать в `results/`:

```bash
curl -L -o checkpoint.zip https://github.com/HermanDp45/marketplace-price-ner/releases/download/v1.0/checkpoint.zip
unzip checkpoint.zip -d results/
rm checkpoint.zip
```

Запустить инференс:

```bash
.venv/bin/python solution.py --model-dir results/checkpoint --input data/test.csv
```

На выходе `answer.csv` - ответ для `test.csv`. Так получен файл `results/answer.csv`.

## 2. Обучить модель и сделать eval

Три команды подряд. Предобученная `sberbank-ai/ruRoberta-large` скачается с Hugging Face Hub при первом запуске, нужен интернет.

Обучение на `train.csv` с оценкой на `val.csv`. После каждой эпохи печатает метрики, лучшую модель по `crossfit` и пороги сохраняет в `artifacts/`:

```bash
.venv/bin/python main.py --model sberbank-ai/ruRoberta-large --output-dir artifacts --eval-batch-size 32
```

Финальная модель: те же 3 эпохи на `train.csv` + `val.csv` с порогами из предыдущего шага. Так получен чекпоинт из Releases:

```bash
.venv/bin/python main.py --model sberbank-ai/ruRoberta-large --output-dir artifacts_final --include-val --postprocessing-config artifacts/run_config.json
```

Ответ на `test.csv`:

```bash
.venv/bin/python solution.py --model-dir artifacts_final --input data/test.csv
```

Ожидаемые метрики на валидации: full около 0,894, crossfit около 0,889. Обучение на GPU недетерминировано, числа могут отличаться в третьем знаке. Всё вместе занимает около 30 минут на одной A100 80 ГБ.
