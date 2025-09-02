import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve
import xgboost as xgb
import joblib
from feature_engineer import FeatureEngineer

df = pd.read_csv("../Fraud.csv")

categorical = ["type", "relation"]
numeric = ["step", "amount", "errorBalanceOrig", "errorBalanceDest"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="first"), categorical)
    ],
    remainder="drop"
)

y = df["isFraud"]
X = df.drop(columns=["isFraud"])
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)

scale = len(y_train[y_train==0]) / len(y_train[y_train==1])
best_params = {
    "subsample": 1.0,
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.1,
    "colsample_bytree": 0.8
}

best_model = xgb.XGBClassifier(
    scale_pos_weight=scale,
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42,
    **best_params
)

pipeline = Pipeline([
    ("feat", FeatureEngineer()),
    ("prep", preprocessor),
    ("clf", best_model)
])

pipeline.fit(X_train, y_train)


y_prob = pipeline.predict_proba(X_test)[:,1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-6)

best_idx = f1_scores.argmax()
best_thresh = thresholds[best_idx]

print("Best Threshold:", best_thresh)
print("Best Precision:", precisions[best_idx])
print("Best Recall:", recalls[best_idx])
print("Best F1:", f1_scores[best_idx])



joblib.dump((pipeline, best_thresh), "fraud_pipeline.pkl")
