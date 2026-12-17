import pandas as pd;
import matplotlib.pyplot as plt
df=pd.read_csv(r"C:\Users\Amanjot  Kaur\Downloads\archive (1).zip")

data=df[["Gender","Age","Annual Income (k$)","Spending Score (1-100)"]]
print(data.head())
threshold=70
high=data[data["Spending Score (1-100)"]>threshold]
print(high)
plt.figure(figsize=(8,5))
# plt.hist(data["math score"], bins=10,edgecolor="black")
plt.scatter(data["Annual Income (k$)"],
            data["Spending Score (1-100)"],
            color="blue")
plt.title("ANNUAL VS SPENDING SCORE")
plt.xlabel("ANNUAL INCOME K$")
plt.ylabel("SPENDING SCORE(1-100)")
plt.grid(True)
plt.show()
high.to_csv("high_spenders.csv", index=False)

print("\nHigh spender list saved as high_spenders.csv")
