
import pandas as pd

df = pd.read_csv(r"C:\Users\Amanjot  Kaur\Downloads\archive.zip")

print("First 5 records:")
print(df.head())

print("\nLast 5 records:")
print(df.tail())


print("\nNumber of rows and columns:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nStatistical information:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())


print("\nNumber of duplicate records:")
print(df.duplicated().sum())

print("\nDuplicate records:")
print(df[df.duplicated()])


print("\nGender values:")
print(df["gender"].unique())

print("\nRace/Ethnicity values:")
print(df["race/ethnicity"].unique())

print("\nParental education values:")
print(df["parental level of education"].unique())

print("\nLunch values:")
print(df["lunch"].unique())

print("\nTest preparation values:")
print(df["test preparation course"].unique())


print("\nMath score range:")
print(df["math score"].min(), df["math score"].max())

print("\nReading score range:")
print(df["reading score"].min(), df["reading score"].max())

print("\nWriting score range:")
print(df["writing score"].min(), df["writing score"].max())


print("\nInvalid Math scores:")
print(df[(df["math score"] < 0) | (df["math score"] > 100)])

print("\nInvalid Reading scores:")
print(df[(df["reading score"] < 0) | (df["reading score"] > 100)])

print("\nInvalid Writing scores:")
print(df[(df["writing score"] < 0) | (df["writing score"] > 100)])


print("\nMissing Math scores:")
print(df["math score"].isnull().sum())

print("\nMissing Reading scores:")
print(df["reading score"].isnull().sum())

print("\nMissing Writing scores:")
print(df["writing score"].isnull().sum())


df = df.drop_duplicates()

print("\nDuplicates after removal:")
print(df.duplicated().sum())


df["math score"] = df["math score"].fillna(
    df["math score"].median()
)

df["reading score"] = df["reading score"].fillna(
    df["reading score"].median()
)

df["writing score"] = df["writing score"].fillna(
    df["writing score"].median()
)

df["math score"] = pd.to_numeric(
    df["math score"],
    errors="coerce"
)

df["reading score"] = pd.to_numeric(
    df["reading score"],
    errors="coerce"
)

df["writing score"] = pd.to_numeric(
    df["writing score"],
    errors="coerce"
)


df["math score"] = df["math score"].fillna(
    df["math score"].median()
)

df["reading score"] = df["reading score"].fillna(
    df["reading score"].median()
)

df["writing score"] = df["writing score"].fillna(
    df["writing score"].median()
)


df["gender"] = (
    df["gender"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.capitalize()
)



df["race/ethnicity"] = (
    df["race/ethnicity"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df["parental level of education"] = (
    df["parental level of education"]
    .astype(str)
    .str.strip()
    .str.title()
)

df["lunch"] = (
    df["lunch"]
    .astype(str)
    .str.strip()
    .str.title()
)

df["test preparation course"] = (
    df["test preparation course"]
    .astype(str)
    .str.strip()
    .str.title()
)


df["gender"] = df["gender"].replace("Nan", "Unknown")

df["race/ethnicity"] = df["race/ethnicity"].replace(
    "Nan", "Unknown"
)

df["parental level of education"] = (
    df["parental level of education"].replace(
        "Nan", "Unknown"
    )
)

df["lunch"] = df["lunch"].replace(
    "Nan", "Unknown"
)

df["test preparation course"] = (
    df["test preparation course"].replace(
        "Nan", "Unknown"
    )
)


print("\nCleaned Dataset:")
print(df)


print("\nMissing values after cleaning:")
print(df.isnull().sum())



print("\nDuplicate records after cleaning:")
print(df.duplicated().sum())


print("\nData types after cleaning:")
print(df.dtypes)

print("\nGender values:")
print(df["gender"].unique())

print("\nRace/Ethnicity values:")
print(df["race/ethnicity"].unique())

print("\nParental Education values:")
print(df["parental level of education"].unique())

print("\nLunch values:")
print(df["lunch"].unique())

print("\nTest Preparation values:")
print(df["test preparation course"].unique())

df.to_csv(
    "student_data_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved as student_data_cleaned.csv")
