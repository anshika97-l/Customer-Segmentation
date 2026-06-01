import pandas as pd

print("MY NEW CODE IS RUNNING")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

#  Dataset
df = pd.read_csv("Mall_Customers.csv")


# Graph 1: Income vs Spending

plt.figure(figsize=(8,6))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    data=df
)

plt.title("Income vs Spending Score")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.show()

print("First graph closed successfully")


# Elbow Method

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42
    )

    kmeans.fit(X)

    wcss.append(kmeans.inertia_)

print("Elbow graph opening...")

plt.figure(figsize=(8,5))

plt.plot(
    range(1,11),
    wcss,
    marker='o'
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.show()

print("Elbow graph closed successfully")

kmeans = KMeans(n_clusters=5, random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Final Clustering with K=3

kmeans = KMeans(n_clusters=3, random_state=42)
y_kmeans = kmeans.fit_predict(X)

df['Cluster'] = y_kmeans

# Plot clusters
plt.figure(figsize=(8,6))

plt.scatter(
    X[y_kmeans == 0]['Annual Income (k$)'],
    X[y_kmeans == 0]['Spending Score (1-100)'],
    s=100,
    c='red',
    label='Cluster 1'
)

plt.scatter(
    X[y_kmeans == 1]['Annual Income (k$)'],
    X[y_kmeans == 1]['Spending Score (1-100)'],
    s=100,
    c='blue',
    label='Cluster 2'
)

plt.scatter(
    X[y_kmeans == 2]['Annual Income (k$)'],
    X[y_kmeans == 2]['Spending Score (1-100)'],
    s=100,
    c='green',
    label='Cluster 3'
)

# Centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=300,
    c='yellow',
    label='Centroids'
)

plt.title("Customer Segments (K=3)")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend()

plt.show()