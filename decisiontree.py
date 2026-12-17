import math
from collections import Counter
data = [
    ['Sunny', 'Weak', 'No'],
    ['Sunny', 'Strong', 'No'],
    ['Rainy', 'Weak', 'Yes'],
    ['Rainy', 'Strong', 'Yes'],
    ['Sunny', 'Weak', 'No'],
    ['Rainy', 'Weak', 'Yes']
]
features = ['Outlook', 'Wind']

def entropy(data):
    labels = [row[-1] for row in data]
    total = len(labels)
    counts = Counter(labels)

    result = 0
    for count in counts.values():
        p = count / total
        result -= p * math.log2(p)

    return result

def information_gain(data, feature):
    parent = entropy(data)
    values = set(row[feature] for row in data)

    weighted = 0
    for value in values:
        subset = [row for row in data if row[feature] == value]
        weighted += (len(subset) / len(data)) * entropy(subset)

    return parent - weighted

def build_tree(data, features):
    labels = [row[-1] for row in data]

 
    if len(set(labels)) == 1:
        return labels[0]

    if not features:
        return Counter(labels).most_common(1)[0][0]

    best = max(features, key=lambda f: information_gain(data, f))

    tree = {features[best]: {}}

    remaining = [f for f in features if f != best]

    for value in set(row[best] for row in data):
        subset = [row for row in data if row[best] == value]

        tree[features[best]][value] = build_tree(subset, remaining)

    return tree

tree = build_tree(data, list(range(len(features))))

print(tree)
