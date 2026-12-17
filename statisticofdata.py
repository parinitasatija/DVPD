import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\Users\Parinita\Downloads\archive (5).zip")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
print(df.head())
df["Date"] = pd.to_datetime(df["Date"])

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nNumerical Variables:")
print(df.select_dtypes(include=np.number).columns.tolist())

print("\nCategorical Variables:")
print(df.select_dtypes(include=["object"]).columns.tolist())

print("\nDate/Time Variables:")
print(df.select_dtypes(include=["datetime"]).columns.tolist())

print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include="object").columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after handling:")
print(df.isnull().sum())
print("\nNumber of duplicate rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nDuplicate rows after removal:")
print(df.duplicated().sum())

print("\nUnique values in categorical columns:")

cat_cols = df.select_dtypes(include="object").columns

for col in cat_cols:
    print("\n", col)
    print(df[col].unique())
print("\nSummary Statistics:")
print(df.select_dtypes("number").describe())
cols = df.select_dtypes("number").columns[:3]

for col in cols:
    print("\n", col)
    print("Mean:", df[col].mean())
    print("Median:", df[col].median())
    print("Mode:", df[col].mode()[0])
for col in cols:
    q1 = df[col].quantile(.25)
    q3 = df[col].quantile(.75)
    print("\n", col)
    print("Min:", df[col].min(), "Max:", df[col].max())
    print("Range:", df[col].max() - df[col].min())
    print("Variance:", df[col].var())
    print("SD:", df[col].std())
    print("Q1:", q1, "Q2:", df[col].median(), "Q3:", q3)
    print("IQR:", q3 - q1)
    print("CV:", (df[col].std() / df[col].mean()) * 100, "%")
    for col in cols:
        print("\n", col, "Skewness:", df[col].skew())
    plt.hist(df[col], bins=20, edgecolor="black")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.title("Distribution of " + col)
    plt.show()
    cat = df.select_dtypes("object").columns[0]

df[cat].value_counts().plot(kind="bar")
plt.xlabel(cat)
plt.ylabel("Frequency")
plt.title("Bar Chart")
plt.xticks(rotation=45)
plt.show()
df[cat].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.ylabel("")
plt.title("Pie Chart")
plt.show()
freq = df[cat].value_counts()
cum = freq.cumsum() / freq.sum() * 100

fig, ax = plt.subplots()
ax.bar(freq.index, freq.values)
ax.set_ylabel("Frequency")
ax.tick_params(axis="x", rotation=45)

ax2 = ax.twinx()
ax2.plot(freq.index, cum, marker="o")
ax2.set_ylabel("Cumulative %")
plt.title("Pareto Chart")
plt.show()
x = df.select_dtypes("number").columns[0]
data = df[x].dropna().astype(int)
  
for s in sorted((data // 10).unique()):
    print(s, "|", " ".join(map(str, sorted(data[data // 10 == s] % 10))))
