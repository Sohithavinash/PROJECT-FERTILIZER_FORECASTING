"""
Fertilizer Forecasting - Model Training Script
Trains a RandomForestClassifier on the Fertilizer Prediction dataset
and saves it as ferti.pkl
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("Fertilizer Prediction.csv")
print("Dataset loaded successfully!")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nNull values:\n{df.isnull().sum()}")

# Encode categorical columns
le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fertilizer = LabelEncoder()

df['Soil Type'] = le_soil.fit_transform(df['Soil Type'])
df['Crop Type'] = le_crop.fit_transform(df['Crop Type'])
df['Fertilizer Name'] = le_fertilizer.fit_transform(df['Fertilizer Name'])

print("\nLabel Encoding done!")
print("Soil Types:", le_soil.classes_)
print("Crop Types:", le_crop.classes_)
print("Fertilizer Names:", le_fertilizer.classes_)

# Features and Target
X = df.drop('Fertilizer Name', axis=1)
y = df['Fertilizer Name']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_fertilizer.classes_))

# Save model
with open('ferti.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved as ferti.pkl!")
print("You can now run app.py to start the web application.")
