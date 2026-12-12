# Ранжирование объявлений для Avito DS Bootcamp

Финальная модель: CatBoostRanker с 180 деревьями, обученный на днях 0–4.

NDCG@10 на валидационном дне 4: _**0.29529220**_.
NDCG@10 на скрытом тесте Stepik: **_0.29069346_**.

## Запуск

Создайте папку `data/` и положите в него `train.csv.gz` и `test.csv.gz`.
Выполните из корня проекта:

```bash
uv sync --locked
uv run python src/train.py
uv run python src/predict.py
```

`train.py` сохраняет модель и TF-IDF-векторизаторы в `artifacts/`. \
`predict.py` создаёт `submission.csv`. 

Сравнение моделей находится в`notebooks/02_experiments.ipynb`.