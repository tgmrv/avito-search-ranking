import pandas as pd
import joblib

from catboost import CatBoostRanker, Pool
from features import add_text_features

test = pd.read_csv("data/test.csv.gz")

print("Загрузка модели и векторизаторов...", flush=True)
model = CatBoostRanker()
model.load_model("artifacts/model.cbm")

tfidf_word = joblib.load("artifacts/tfidf_word.pkl")
tfidf_char = joblib.load("artifacts/tfidf_char.pkl")

test = add_text_features(test, tfidf_word, tfidf_char)

features = model.feature_names_
cat_features = ["category", "location_id"]

test = test.sort_values("search_id")

test_pool = Pool(
    data=test[features],
    group_id=test["search_id"],
    cat_features=cat_features,
)

print("Предсказывание score...", flush=True)
test["score"] = model.predict(test_pool)

submission = test[["search_id", "item_id", "score"]]

submission.to_csv("submission.csv", index=False)

print(submission.head())
print(submission.shape)