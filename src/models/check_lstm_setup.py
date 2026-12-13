
import pandas as pd
import numpy as np
import tensorflow as tf

DATA_PATH = "dataset/processed/weather_2024.csv"

print("TensorFlow version:", tf.__version__)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nSample records:")
print(df.head())

print("\nUnique geographical points:", df["point_id"].nunique())

print("\nDate range:")
print(df["time"].min(), "to", df["time"].max())

print("\nMissing values:")
print(df.isnull().sum().sum())
