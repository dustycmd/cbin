import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA

# 1. Generate artificial data
X, y = make_classification(
    n_samples=300, 
    n_features=10, 
    n_informative=5, 
    random_state=42
)

# 2. Apply PCA (Data is centered automatically, but not scaled)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# 3. Print the Explained Variance Ratio
print("Explained Variance Ratio:")
for i, ratio in enumerate(pca.explained_variance_ratio_):
    print(f"PC{i+1}: {ratio:.2%}")

# 4. Plot
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='plasma', edgecolors='k')
plt.title('2D PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True, alpha=0.3)
plt.show()