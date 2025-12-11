import numpy as np
import pandas as pd
from joblib import load
from sklearn.model_selection import train_test_split
from src.data.preprocessing import create_full_pipeline 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def load_housing_data(housing_path="dataset/housing"):
    csv_path = "dataset/housing/housing.csv"
    print(f"Memuat data dari: {csv_path}")
    return pd.read_csv(csv_path)

# Muat data
housing_df = load_housing_data()

# Data Training dan Testing.
train_set, test_set = train_test_split(housing_df, test_size=0.2, random_state=42)

# Fitur (X) dan Target (y) untuk data training
X_train = train_set.drop("median_house_value", axis=1)
y_train = train_set["median_house_value"].copy()

# Fitur (X) dan Target (y) untuk data testing
X_test = test_set.drop("median_house_value", axis=1)
y_test = test_set["median_house_value"].copy()

print(f"\nData Training (mentah) memiliki {X_train.shape[0]} baris.")

full_pipeline = create_full_pipeline()

X_train_prepared = full_pipeline.fit_transform(X_train)
X_test_prepared = full_pipeline.transform(X_test)


# Validasi Hasil
print("\n--- Validasi Hasil Pembersihan ---")
print(f"Bentuk X_train mentah: {X_train.shape}")
print(f"Bentuk X_train yang sudah dipersiapkan (siap ML): {X_train_prepared.shape}") 
print(f"Bentuk X_test yang sudah dipersiapkan (siap ML): {X_test_prepared.shape}")

print("\nLima baris pertama data training yang sudah bersih (array numpy):")
print(X_train_prepared[:5])

# Latih Model Regresi Linier 
print("\n--- 5. Melatih Model Regresi Linier ---")
lin_reg = LinearRegression()
lin_reg.fit(X_train_prepared, y_train)

# Evaluasi pada data Training
housing_predictions = lin_reg.predict(X_train_prepared)
lin_mse = mean_squared_error(y_train, housing_predictions)
lin_rmse = np.sqrt(lin_mse)

print(f"RMSE Regresi Linier (Training): ${lin_rmse:,.2f}") 

# Evaluasi Silang 
from sklearn.model_selection import cross_val_score
from joblib import dump 

print("\n--- 6. Evaluasi Cross-Validation (Model lebih kuat) ---")
from sklearn.ensemble import RandomForestRegressor

# Model Random Forest
forest_reg = RandomForestRegressor(n_estimators=100, random_state=42)

scores = cross_val_score(
    forest_reg, 
    X_train_prepared, 
    y_train, 
    scoring="neg_mean_squared_error", 
    cv=10
)
forest_rmse_scores = np.sqrt(-scores)

print(f"Random Forest - Skor Cross-Val (10 lipatan): {forest_rmse_scores.round(2)}")
print(f"Random Forest - Rata-rata RMSE: ${forest_rmse_scores.mean():,.2f}")

# Simpan Pipeline dan Model 
dump(full_pipeline, 'full_pipeline.joblib')
forest_reg.fit(X_train_prepared, y_train)
dump(forest_reg, 'random_forest_model.joblib')
print("\nPipeline dan Model Random Forest sudah disimpan menggunakan joblib.")

print("\n--- 8. Evaluasi Final pada Data Testing ---")
final_model = load('random_forest_model.joblib')

# Prediksi pada data Testing yang sudah dipersiapkan
final_predictions = final_model.predict(X_test_prepared)

# Hitung RMSE pada data Testing
final_mse = mean_squared_error(y_test, final_predictions)
final_rmse = np.sqrt(final_mse)

print(f"Random Forest - RMSE FINAL (Data Testing): ${final_rmse:,.2f}")
print("\n🎉 Proses ML Pipeline telah selesai dan model berhasil disimpan.")