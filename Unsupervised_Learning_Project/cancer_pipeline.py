
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA, FastICA
from sklearn.random_projection import GaussianRandomProjection
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("/Users/poojaamin/Downloads/global_cancer_patients_2015_2024.csv")

X = df.drop(columns=["Patient_ID", "Country_Region", "Cancer_Type", "Cancer_Stage"])
y = df["Target_Severity_Score"]

X["Gender"] = LabelEncoder().fit_transform(X["Gender"])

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
        sns.scatterplot(x=X_input[:, 0], y=X_input[:, 1], hue=kmeans_labels, palette="coolwarm", s=10)
        plt.title(f"{title_prefix} KMeans")
        plt.subplot(1, 2, 2)
        sns.scatterplot(x=X_input[:, 0], y=X_input[:, 1], hue=gmm_labels, palette="coolwarm", s=10)
        plt.title(f"{title_prefix} EM-GMM")
        plt.tight_layout()
        plt.savefig(f"{title_prefix.lower().replace(' ', '_')}_clustering(cancer_data).png")
        plt.close()

    return kmeans_score, gmm_score

cluster_and_score(X_scaled, "Raw Data")

pca_raw_2d = PCA(n_components=2)
X_raw_2d = pca_raw_2d.fit_transform(X_scaled)
cluster_and_score(X_raw_2d, "Raw Data (PCA 2D)")

pca = PCA(n_components=5)
X_pca = pca.fit_transform(X_scaled)
print("PCA Explained Variance Ratio:", pca.explained_variance_ratio_[:5])
cluster_and_score(X_pca[:, :2], "PCA (2D)")
cluster_and_score(X_pca, "PCA (5D)")

ica = FastICA(n_components=5, random_state=42)
X_ica = ica.fit_transform(X_scaled)
X_ica = np.nan_to_num(X_ica)  
cluster_and_score(X_ica[:, :2], "ICA (2D)")
cluster_and_score(X_ica, "ICA (5D)")

rp = GaussianRandomProjection(n_components=5, random_state=42)
X_rp = rp.fit_transform(X_scaled)
cluster_and_score(X_rp[:, :2], "RP (2D)")
cluster_and_score(X_rp, "RP (5D)")

def train_nn(X_reduced, y, label):
    y_binned = pd.qcut(y, q=2, labels=False)  
    X_train, X_test, y_train, y_test = train_test_split(X_reduced, y_binned, test_size=0.2, random_state=42)
    clf = MLPClassifier(hidden_layer_sizes=(50,), max_iter=300, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"NN Accuracy on {label}: {acc:.4f}")
    return acc

train_nn(X_pca, y, "PCA")
train_nn(X_ica, y, "ICA")
train_nn(X_rp, y, "RP")
