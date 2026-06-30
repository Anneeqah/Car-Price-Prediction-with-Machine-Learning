J

# **TASK 3: Car Price Prediction with Machine Learning**
"""

# ==========================================
# CAR PRICE PREDICTION USING ML
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_style("whitegrid")

# ==========================================
# 1. LOAD DATA (WITH FALLBACK DATASET)
# ==========================================

try:
    df = pd.read_csv("car_data.csv")  # replace with your dataset file
    print("Dataset loaded successfully!")

except FileNotFoundError:
    print("Dataset not found! Using synthetic car dataset...")

    np.random.seed(42)
    n = 300

    df = pd.DataFrame({
        "Brand": np.random.choice(["Toyota", "Honda", "BMW", "Audi"], n),
        "Horsepower": np.random.randint(70, 400, n),
        "Mileage": np.random.randint(5, 25, n),
        "Age": np.random.randint(1, 15, n),
        "EngineSize": np.random.uniform(1.0, 5.0, n),
        "Price": np.random.randint(5000, 80000, n)
    })

print(df.head())

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================

df.dropna(inplace=True)

# Encode categorical feature (Brand)
le = LabelEncoder()
df["Brand"] = le.fit_transform(df["Brand"])

# ==========================================
# 3. FEATURE SELECTION
# ==========================================

X = df[["Brand", "Horsepower", "Mileage", "Age", "EngineSize"]]
y = df["Price"]

# Scaling features (important for regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ==========================================
# 5. MODEL TRAINING
# ==========================================

model = LinearRegression()
model.fit(X_train, y_train)

# ==========================================
# 6. PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# 7. EVALUATION
# ==========================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Performance:")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# ==========================================
# 8. VISUALIZATION
# ==========================================

plt.figure(figsize=(6,5))
plt.scatter(y_test, y_pred, color="blue")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.show()

# Feature importance (for Linear Regression)
importance = model.coef_
features = ["Brand", "Horsepower", "Mileage", "Age", "EngineSize"]

plt.figure(figsize=(7,4))
sns.barplot(x=importance, y=features)
plt.title("Feature Importance")
plt.show()