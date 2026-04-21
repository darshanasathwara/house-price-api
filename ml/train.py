import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv("data/india_housing.csv")

X = df[["area", "bhk", "bathrooms", "location"]]
y = df["price"]

# Split columns properly
numeric_features = ["area", "bhk", "bathrooms"]
categorical_features = ["location"]

# Preprocessing pipeline
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# Full ML pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
])




# Train
model.fit(X, y)

# Save full pipeline
joblib.dump(model, "model/model.joblib")
OneHotEncoder(handle_unknown="ignore")
print("Fixed pipeline trained successfully!")