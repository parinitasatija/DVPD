import pandas as pd;
import matplotlib.pyplot as plt
df=pd.read_csv(r"C:\Users\Parinita\Downloads\archive.zip")

data=df[["gender","math score"]]
print(data.head())
threshold=50
filtered_data=data[data["math score"]<threshold]
print(filtered_data)
plt.figure(figsize=(8,5))
plt.hist(data["math score"], bins=10,edgecolor="black")
plt.title("distribution of mathscore")
plt.xlabel("Maths score")
plt.ylabel("No. of students")
plt.grid(axis="y",linestyle="--",alpha=0.7)
plt.show()
