# Ранжирование объявлений для Avito DS Bootcamp

Финальная модель: CatBoostRanker с 180 деревьями, обученный на днях 0–4.

NDCG@10 на валидационном дне 4: _**0.29529220**_. \
NDCG@10 на скрытом тесте Stepik: **_0.29069346_**.

## Запуск

Требования: **Python 3.12+ и uv**.

Клонируйте репозиторий:

```bash
git clone https://github.com/tgmrv/avito-search-ranking.git
cd avito-search-ranking
```

Создайте папку `data/` и поместите в неё файлы
`train.csv.gz` и `test.csv.gz` из условия задания.

Выполните из корня проекта:

```bash
uv sync --locked
uv run --locked python src/train.py
uv run --locked python src/predict.py
uv run python data/pack_submission.py submission.csv --candidates data/test.csv.gz --output submission-top10.txt
```

`train.py` сохраняет обученную модель и TF-IDF-векторизаторы
в папку `artifacts/`.

`predict.py` создаёт файл `submission.csv` в корне проекта.

Сравнение моделей находится в `notebooks/02_experiments.ipynb`.
