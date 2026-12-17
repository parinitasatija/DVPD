import random

def function(x):
    return x ** 2

print("----- SGD -----")

x = float(input("Enter initial value of x for SGD: "))
learning_rate = float(input("Enter learning rate: "))
iterations = int(input("Enter number of iterations: "))

for i in range(iterations):

   
    gradient = 2 * x


    x = x - learning_rate * gradient

    print("Iteration:", i + 1,
          "Gradient:", round(gradient, 4),
          "x:", round(x, 4),
          "f(x):", round(function(x), 4))

print("SGD Final Solution:", round(x, 4))




print("\n----- GENETIC ALGORITHM -----")

population_size = 10
generations = 20

population = []

for i in range(population_size):
    population.append(random.uniform(-10, 10))

for generation in range(generations):

    population.sort(key=function)

    parents = population[:population_size // 2]

    new_population = parents.copy()

    while len(new_population) < population_size:

        parent1 = random.choice(parents)
        parent2 = random.choice(parents)

        child = (parent1 + parent2) / 2

        child = child + random.uniform(-1, 1)

        new_population.append(child)

    population = new_population

    best = min(population, key=function)

    print("Generation:", generation + 1,
          "Best x:", round(best, 4),
          "f(x):", round(function(best), 4))

print("GA Final Solution:", round(best, 4))
