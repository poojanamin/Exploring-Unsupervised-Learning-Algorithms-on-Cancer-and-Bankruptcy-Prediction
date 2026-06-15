
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA, FastICA
from sklearn.random_projection import GaussianRandomProjection
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("/Users/poojaamin/Downloads/Company Bankruptcy/company_bankruptcy_data.csv")
X = df.drop(columns=["Bankrupt?"])
y = df["Bankrupt?"]
X.columns = X.columns.str.strip()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

def cluster_and_score(X_input, title_prefix):
    kmeans = KMeans(n_clusters=2, random_state=42)
    kmeans_labels = kmeans.fit_predict(X_input)
    kmeans_score = silhouette_score(X_input, kmeans_labels)

    gmm = GaussianMixture(n_components=2, random_state=42)
    gmm_labels = gmm.fit_predict(X_input)
    gmm_score = silhouette_score(X_input, gmm_labels)

    print(f"{title_prefix} - KMeans Silhouette Score: {kmeans_score:.4f}")
    print(f"{title_prefix} - EM (GMM) Silhouette Score: {gmm_score:.4f}")

    if X_input.shape[1] == 2:
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        sns.scatterplot(x=X_input[:, 0], y=X_input[:, 1], hue=kmeans_labels, palette="viridis", s=10)
        plt.title(f"{title_prefix} KMeans")
        plt.subplot(1, 2, 2)
        sns.scatterplot(x=X_input[:, 0], y=X_input[:, 1], hue=gmm_labels, palette="viridis", s=10)
        plt.title(f"{title_prefix} EM-GMM")
        plt.tight_layout()
        plt.savefig(f"{title_prefix.lower().replace(' ', '_')}_clustering(bankruptcy_data).png")
        plt.close()

    return kmeans_score, gmm_score

cluster_and_score(X_scaled, "Raw Data")

pca_raw_2d = PCA(n_components=2)
X_raw_2d = pca_raw_2d.fit_transform(X_scaled)
cluster_and_score(X_raw_2d, "Raw Data (PCA 2D)")

pca = PCA(n_components=10)
X_pca = pca.fit_transform(X_scaled)
print("PCA Explained Variance Ratio:", pca.explained_variance_ratio_[:5])
cluster_and_score(X_pca[:, :2], "PCA (2D)")
cluster_and_score(X_pca, "PCA (10D)")

ica = FastICA(n_components=10, random_state=42)
X_ica = ica.fit_transform(X_scaled)
X_ica = np.nan_to_num(X_ica)  
cluster_and_score(X_ica[:, :2], "ICA (2D)")
cluster_and_score(X_ica, "ICA (10D)")

rp = GaussianRandomProjection(n_components=10, random_state=42)
X_rp = rp.fit_transform(X_scaled)
cluster_and_score(X_rp[:, :2], "RP (2D)")
cluster_and_score(X_rp, "RP (10D)")

def train_nn(X_reduced, y, label):
    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=42)
    clf = MLPClassifier(hidden_layer_sizes=(50,), max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"NN Accuracy on {label}: {acc:.4f}")
    return acc

train_nn(X_pca, y, "PCA")
train_nn(X_ica, y, "ICA")
train_nn(X_rp, y, "RP")


datasets = ["Cancer", "Cancer", "Cancer", "Bankruptcy", "Bankruptcy", "Bankruptcy"]
methods = ["PCA", "ICA", "RP", "PCA", "ICA", "RP"]
accuracy = [99.7, 99.7, 77.7, 96.3, 96.3, 95.9]

plt.figure(figsize=(10, 6))
bars = plt.bar(
    [f"{d}\n{m}" for d, m in zip(datasets, methods)],
    accuracy,
    color='orange'
)
plt.ylim(70, 100)
plt.ylabel("Neural Network Accuracy (%)")
plt.title("Neural Network Accuracy on Dimensionality Reduction Methods", pad=20)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f"{yval:.1f}%", ha='center', va='bottom')

plt.savefig("nn_accuracy_barplot.png")
plt.show()

