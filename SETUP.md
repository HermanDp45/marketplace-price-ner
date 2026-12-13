# Установка и запуск

Все команды выполняются из корня проекта. Обучение и инференс проверены на Python 3.12, torch 2.6.0 (CUDA 12.4), transformers 4.49.0 и одной GPU A100 80 ГБ.

## Окружение

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Если системный Python собран без `ensurepip`, окружение создаётся через `virtualenv`:

```bash
python3 -m pip install --target .bootstrap virtualenv
PYTHONPATH=.bootstrap python3 -m virtualenv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Данные

Данные Авито в репозиторий не входят. Архив из условия задачи нужно распаковать так, чтобы в корне проекта получилась такая раскладка:

```
data/
    train.csv
    val.csv
    test.csv
```

Предобученные модели `DeepPavlov/rubert-base-cased` и `sberbank-ai/ruRoberta-large` скачиваются с Hugging Face Hub при первом запуске и складываются в `.cache/` в корне проекта, нужен доступ к сети.

## Как получить `results/answer.csv`

1. Обучение на `train.csv` с оценкой на `val.csv`. После каждой эпохи скрипт оценивает модель, подбирает пороги по вертикалям и сохраняет лучший по `crossfit` чекпоинт вместе с `run_config.json`.

    ```bash
    .venv/bin/python main.py --model sberbank-ai/ruRoberta-large --output-dir artifacts --eval-batch-size 32
    ```

    Ожидаемый результат в `artifacts/val_scores.json`: `macro_f1` около 0,894, `crossfit_macro_f1` около 0,889. Обучение на GPU недетерминировано, поэтому числа могут отличаться в третьем знаке.

2. Финальная модель на `train.csv` + `val.csv` с порогами из первого шага.

    ```bash
    .venv/bin/python main.py --model sberbank-ai/ruRoberta-large --output-dir artifacts_final --include-val --postprocessing-config artifacts/run_config.json
    ```

3. Ответ на `test.csv`.

    ```bash
    .venv/bin/python solution.py --model-dir artifacts_final --input data/test.csv --output results/answer.csv
    ```

## Время

На одной A100 80 ГБ эпоха обучения занимает около 3,5 минут. Первый шаг с оценкой после каждой эпохи - 12-15 минут. Второй и третий шаги вместе - ещё около 15 минут (оценка).

## Дополнительно

Ответ на валидации с печатью метрик. Пороги берутся из `run_config.json` указанной папки:

```bash
.venv/bin/python solution.py --model-dir artifacts --input data/val.csv --output val_answer.csv
```

Ансамбль: в `--model-dir` можно передать несколько папок, тогда уверенность совпавших фрагментов усредняется, а пороги задаются ключом `--postprocessing-config`.
