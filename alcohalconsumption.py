import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\Parinita\Downloads\archive (2).zip")
print(df.columns)
data = df[["sex", "age", "Dalc", "Walc"]]
at_risk = data[(data["Dalc"] >= 4) | (data["Walc"] >= 4)]
print(at_risk)
at_risk.groupby("sex")[["Dalc", "Walc"]].mean().plot(
    kind="bar"
)
plt.xlabel("Gender")
plt.ylabel("Average Alcohol Consumption")
plt.title("Alcohol Consumption by Gender")
plt.xticks(rotation=0)
plt.show()
at_risk.to_csv("at_risk_students.csv", index=False)
