import random

def function(x):
    return x ** 2

def gradient(x):
    return 2 * x


x = float(input("Enter initial value of x: "))
learning_rate = float(input("Enter learning rate: "))


iterations = 20

for i in range(iterations):

    
    noise = random.uniform(-0.2, 0.2)

    grad = gradient(x) + noise


    x = x - learning_rate * grad

    print("Iteration:", i + 1,
          "x =", round(x, 4),
          "f(x) =", round(function(x), 4))

print("Final value of x:", round(x, 4))
