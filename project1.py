# ================================
# DATA CLEANING & VISUALIZATION PROJECT
# GOOGLE COLAB VERSION
# ================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Upload CSV file
from google.colab import files

uploaded = files.upload()

# Get uploaded file name
file_name = list(uploaded.keys())[0]

# Read dataset
df = pd.read_csv(file_name)

# Display first 5 rows
print("FIRST 5 ROWS")
print(df.head())

# Dataset info
print("\nDATASET INFO")
print(df.info())

# Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Remove duplicates
df = df.drop_duplicates()

print("\nDuplicates removed successfully")

# Numerical columns
numeric_columns = df.select_dtypes(include=['number']).columns

# Fill missing numerical values
for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())

# Categorical columns
categorical_columns = df.select_dtypes(include=['object']).columns

# Fill missing categorical values
for col in categorical_columns:
    if not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values handled successfully")

# Remove outliers
for col in numeric_columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("\nOutliers removed successfully")

# Save cleaned dataset
df.to_csv('cleaned_data.csv', index=False)

print("\nCleaned dataset saved successfully")

# ================================
# VISUALIZATION
# ================================

# Histogram
if len(numeric_columns) > 0:

    plt.figure(figsize=(8,5))

    df[numeric_columns[0]].hist()

    plt.title("Histogram")
    plt.xlabel(numeric_columns[0])
    plt.ylabel("Frequency")

    plt.show()

# Boxplot
if len(numeric_columns) > 0:

    plt.figure(figsize=(8,5))

    sns.boxplot(x=df[numeric_columns[0]])

    plt.title("Boxplot")

    plt.show()

# Heatmap
if len(numeric_columns) > 1:

    plt.figure(figsize=(10,6))

    sns.heatmap(df[numeric_columns].corr(),
                annot=True,
                cmap='coolwarm')

    plt.title("Correlation Heatmap")

    plt.show()

# Countplot
if len(categorical_columns) > 0:

    plt.figure(figsize=(8,5))

    sns.countplot(x=df[categorical_columns[0]])

    plt.xticks(rotation=45)

    plt.title("Count Plot")

    plt.show()

# Final output
print("\nFINAL DATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns)