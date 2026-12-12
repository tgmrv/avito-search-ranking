from pathlib import Path

import pandas as pd
import joblib

from catboost import CatBoostRanker, Pool
from features import fit_vectorizers, add_text_features

print("Загрузка данных...", flush=True)
train = pd.read_csv("data/train.csv.gz")

print("Обучение TF-IDF векторизаторов...", flush=True)
tfidf_word, tfidf_char = fit_vectorizers(train)

print("Добавление новых текстовых признаков...", flush=True)
train = add_text_features(train, tfidf_word, tfidf_char)

features = train.columns.drop([
    "search_id",
    "item_id",
    "day",
    "target",
    "query",
    "title",
]).tolist()

cat_features = ["category", "location_id"]

train = train.sort_values("search_id")

train_pool = Pool(
    data=train[features],
    label=train["target"],
    group_id=train["search_id"],
    cat_features=cat_features,
)

model = CatBoostRanker(
    iterations=180,
    depth=8,
    learning_rate=0.0331974823442257,
    l2_leaf_reg=5.852683292377089,
    random_strength=3.307650337129787,
    loss_function="YetiRank:mode=NDCG;top=10;dcg_denominator=LogPosition",
    random_seed=42,
    verbose=50,
    allow_writing_files=False,
)

print("Обучение модели...", flush=True)
model.fit(train_pool)

Path("artifacts").mkdir(exist_ok=True)

model.save_model("artifacts/model.cbm")

joblib.dump(tfidf_word, "artifacts/tfidf_word.pkl")
joblib.dump(tfidf_char, "artifacts/tfidf_char.pkl")

print("Обучение завершено! Модель сохранена в artifacts/", flush=True)