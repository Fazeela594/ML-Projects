import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# ======================
# 1. LOAD DATA
# ======================
df = pd.read_csv("Data/Telco-Customer-Churn.csv")

# clean
df.dropna(inplace=True)

# target encode
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ======================
# 2. PREPROCESSING
# ======================
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

# ======================
# 3. MODELS
# ======================
log_model = LogisticRegression(max_iter=1000)
rf_model = RandomForestClassifier()

# ======================
# 4. PIPELINES
# ======================
pipe_lr = Pipeline([
    ("preprocessor", preprocessor),
    ("model", log_model)
])

pipe_rf = Pipeline([
    ("preprocessor", preprocessor),
    ("model", rf_model)
])

# ======================
# 5. SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# 6. TRAIN
# ======================
pipe_lr.fit(X_train, y_train)
pipe_rf.fit(X_train, y_train)

# ======================
# 7. EVALUATION
# ======================
lr_pred = pipe_lr.predict(X_test)
rf_pred = pipe_rf.predict(X_test)

print("\nLOGISTIC REGRESSION")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print("F1:", f1_score(y_test, lr_pred))

print("\nRANDOM FOREST")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("F1:", f1_score(y_test, rf_pred))

# ======================
# 8. GRID SEARCH (BEST MODEL)
# ======================
param_grid = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [None, 10, 20]
}

grid = GridSearchCV(pipe_rf, param_grid, cv=3, n_jobs=-1)
grid.fit(X_train, y_train)

print("\nBEST PARAMS:", grid.best_params_)

# ======================
# 9. SAVE MODEL
# ======================
joblib.dump(grid.best_estimator_, "churn_pipeline.pkl")

print("\nModel saved successfully!")