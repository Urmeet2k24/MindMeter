import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ============================
# LOAD DATA
# ============================
df = pd.read_csv("../dataset/StressLevelDataset.csv")

print("Dataset shape:", df.shape)

# ============================
# FEATURES & TARGET
# ============================
X = df.drop("stress_level", axis=1)
y = df["stress_level"]

# ============================
# TRAIN TEST SPLIT
# ============================
X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================
# PIPELINE (BEST PRACTICE)
# ============================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# ============================
# TRAIN
# ============================
pipeline.fit(X_train,y_train)

# ============================
# EVALUATE
# ============================
pred = pipeline.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test,pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test,pred))

# ============================
# SAVE MODEL
# ============================
joblib.dump(pipeline,"../model/stress_modeltain.pkl")
joblib.dump(X.columns.tolist(),"../model/featurestrain.pkl")

print("\n✅ Model saved successfully")