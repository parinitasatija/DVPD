import numpy as np


n = int(input("Enter number of dimensions: "))

print("Enter coordinates of the first point:")
X = np.array([float(input()) for i in range(n)])

print("Enter coordinates of the second point:")
Y = np.array([float(input()) for i in range(n)])

diff = X - Y

distance = np.sqrt(np.sum(diff ** 2))

print("Euclidean Distance:", distance)
