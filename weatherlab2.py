import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the dataset
df = pd.read_csv(r"C:\Users\Parinita\Downloads\archive (4).zip")

# 2. Keep only timestamp and temperature columns
data = df[["datetime_utc", " _tempm"]]

# 3. Convert timestamp to datetime format
data["datetime_utc"] = pd.to_datetime(data["datetime_utc"])

# 4. Choose temperature thresholds
# Extremely hot = 40°C or above
# Extremely cold = 5°C or below

extreme_days = data[
    (data[" _tempm"] >= 40) |
    (data[" _tempm"] <= 5)
]

# 5. Inspect the filtered records
print("Extreme Temperature Days:")
print(extreme_days)

# 6. Plot the temperature trend
plt.figure(figsize=(12, 6))

plt.plot(
    data["datetime_utc"],
    data[" _tempm"],
    label="Temperature"
)

# Highlight extreme days
plt.scatter(
    extreme_days["datetime_utc"],
    extreme_days[" _tempm"],
    label="Extreme Days"
)

plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.title("Delhi Temperature Trend")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.show()

# 7. Save extreme-day list
extreme_days.to_csv("extreme_days.csv", index=False)

print("Extreme-day list saved successfully.")
