
import numpy as np
n = int(input("Enter number of observations: "))
m = int(input("Enter number of features: "))

data = []

print("Enter the dataset row by row:")

for i in range(n):
    row = []
    for j in range(m):
        value = float(input(f"Observation {i+1}, Feature {j+1}: "))
        row.append(value)
    data.append(row)

data = np.array(data)

mean = np.mean(data, axis=0)

print("\nMean of each feature:")
print(mean)

cov_matrix = np.cov(data, rowvar=False)

print("\nCovariance Matrix:")
print(cov_matrix)

try:
    inv_cov = np.linalg.inv(cov_matrix)

    print("\nInverse Covariance Matrix:")
    print(inv_cov)

    print("\nEnter coordinates of the first point:")
    X = np.array([
        float(input(f"X[{i+1}]: ")) for i in range(m)
    ])

    print("Enter coordinates of the second point:")
    Y = np.array([
        float(input(f"Y[{i+1}]: ")) for i in range(m)
    ])

    
    diff = X - Y

    
    distance_squared = diff.T @ inv_cov @ diff
    distance = np.sqrt(distance_squared)

    print("\nDifference vector:")
    print(diff)

    print("\nSquared Mahalanobis Distance:")
    print(distance_squared)

    print("\nMahalanobis Distance:")
    print(distance)

except np.linalg.LinAlgError:
    print("\nError: Covariance matrix is singular.")
    print("Provide more observations or use a suitable method")
    print("for handling a singular covariance matrix.")
