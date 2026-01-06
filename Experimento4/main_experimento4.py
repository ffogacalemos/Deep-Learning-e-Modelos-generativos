import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# Scikit-learn
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.dummy import DummyClassifier  # <--- NOVA IMPORTAÇÃO NECESSÁRIA

# MiniSom
from minisom import MiniSom

# ==========================================================
# CONFIGURAÇÕES
# ==========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 128
epochs_cnn = 5
num_classes = 10
min_cluster_size = 30

som_sizes_to_test = [(5, 5), (10, 10), (15, 15)]


# ==========================================================
# 1. CNN E EXTRAÇÃO DE FEATURES
# ==========================================================
class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 7 * 7, num_classes)

    def forward(self, x, return_features=False):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        features = x.view(x.size(0), -1)
        if return_features:
            return features
        return self.fc(features)


def train_cnn(model, loader):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs_cnn):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    print(f"CNN Treinada. Loss final: {loss.item():.4f}")


def extract_features(model, loader):
    model.eval()
    X, y = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            feats = model(images, return_features=True)
            X.append(feats.cpu().numpy())
            y.append(labels.numpy())
    return np.vstack(X), np.hstack(y)


# ==========================================================
# 2. FUNÇÃO DE PUREZA DOS CLUSTERS
# ==========================================================
def calculate_purity_metrics(clusters, labels):
    unique_clusters = np.unique(clusters, axis=0)
    total_samples = len(labels)
    weighted_purity_sum = 0

    cluster_stats = {}

    for cluster in unique_clusters:
        idx = np.all(clusters == cluster, axis=1)
        cluster_labels = labels[idx]
        count = len(cluster_labels)

        if count == 0: continue

        counts = Counter(cluster_labels)
        most_common_class, most_common_count = counts.most_common(1)[0]

        purity = most_common_count / count
        weighted_purity_sum += purity * count

        cluster_stats[tuple(cluster)] = {
            'count': count,
            'dominant_class': most_common_class,
            'purity': purity
        }

    avg_purity = weighted_purity_sum / total_samples
    return avg_purity, cluster_stats


# ==========================================================
# PREPARAÇÃO DOS DADOS
# ==========================================================
transform = transforms.Compose([transforms.ToTensor()])
train_data = datasets.MNIST("data", train=True, download=True, transform=transform)
test_data = datasets.MNIST("data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

print("--- 1. Treinando CNN (Feature Extractor) ---")
cnn = CNNFeatureExtractor().to(device)
train_cnn(cnn, train_loader)

X_train, y_train = extract_features(cnn, train_loader)
X_test, y_test = extract_features(cnn, test_loader)

resultados = {}

# ==========================================================
# 3. MODELOS GLOBAIS
# ==========================================================
print("\n--- 2. Treinando Modelos Globais ---")

# Bagging + MLP
print("Treinando Bagging + MLP...")
bagging_mlp = BaggingClassifier(
    estimator=MLPClassifier(hidden_layer_sizes=(128,), max_iter=200),
    n_estimators=5, n_jobs=-1
)
bagging_mlp.fit(X_train, y_train)
acc_bag = accuracy_score(y_test, bagging_mlp.predict(X_test))
resultados['Global Bagging MLP'] = {'acc': acc_bag, 'purity': '-'}

# SVM Global
print("Treinando SVM Global...")
svm_global = SVC(kernel="rbf", gamma="scale")
svm_global.fit(X_train, y_train)
acc_svm = accuracy_score(y_test, svm_global.predict(X_test))
resultados['Global SVM'] = {'acc': acc_svm, 'purity': '-'}

# ==========================================================
# 4. LOOP VARIANDO TAMANHO DO SOM
# ==========================================================
print("\n--- 3. Iniciando Experimentos com SOM ---")


def som_clusters(som, X):
    return np.array([som.winner(x) for x in X])


def predict_local_experts(X, clusters, local_models, fallback_model):
    preds = []
    for x, c in zip(X, clusters):
        model = local_models.get(tuple(c))
        if model:
            preds.append(model.predict([x])[0])
        else:
            preds.append(fallback_model.predict([x])[0])
    return np.array(preds)


for grid_size in som_sizes_to_test:
    print(f"\n>>> Testando SOM {grid_size} ...")

    # A. Treina SOM
    som = MiniSom(grid_size[0], grid_size[1], X_train.shape[1], sigma=1.0, learning_rate=0.5)
    som.random_weights_init(X_train)
    som.train_random(X_train, 3000)

    # B. Mapeia Clusters
    train_clusters = som_clusters(som, X_train)
    test_clusters = som_clusters(som, X_test)

    # C. Analisa Pureza
    purity, _ = calculate_purity_metrics(train_clusters, y_train)
    print(f"   Pureza Média dos Clusters: {purity:.2%}")

    # D. Treina Especialistas Locais (MLP)
    unique_clusters = np.unique(train_clusters, axis=0)
    local_mlps = {}

    for cluster in unique_clusters:
        idx = np.all(train_clusters == cluster, axis=1)

        # Filtra dados do cluster
        X_c = X_train[idx]
        y_c = y_train[idx]

        if np.sum(idx) >= min_cluster_size:
            # CORREÇÃO AQUI: Verifica se há mais de 1 classe
            if len(np.unique(y_c)) > 1:
                mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=200)
            else:
                # Se só tem 1 classe, usa Dummy para prever a constante
                mlp = DummyClassifier(strategy="most_frequent")

            mlp.fit(X_c, y_c)
            local_mlps[tuple(cluster)] = mlp

    # Avalia SOM + MLP
    y_pred_som_mlp = predict_local_experts(X_test, test_clusters, local_mlps, bagging_mlp)
    acc_som_mlp = accuracy_score(y_test, y_pred_som_mlp)
    resultados[f'SOM {grid_size} + MLP Local'] = {'acc': acc_som_mlp, 'purity': purity}

    # E. Treina Especialistas Locais (SVM)
    local_svms = {}
    for cluster in unique_clusters:
        idx = np.all(train_clusters == cluster, axis=1)

        # Filtra dados do cluster
        X_c = X_train[idx]
        y_c = y_train[idx]

        if np.sum(idx) >= min_cluster_size:
            # CORREÇÃO AQUI: Verifica se há mais de 1 classe para SVM
            if len(np.unique(y_c)) > 1:
                svm = SVC(kernel="rbf")
            else:
                # Se for cluster puro, usa Dummy
                svm = DummyClassifier(strategy="most_frequent")

            svm.fit(X_c, y_c)
            local_svms[tuple(cluster)] = svm

    # Avalia SOM + SVM
    y_pred_som_svm = predict_local_experts(X_test, test_clusters, local_svms, svm_global)
    acc_som_svm = accuracy_score(y_test, y_pred_som_svm)
    resultados[f'SOM {grid_size} + SVM Local'] = {'acc': acc_som_svm, 'purity': purity}

# ==========================================================
# 5. RESUMO FINAL
# ==========================================================
print("\n" + "=" * 60)
print("RESUMO COMPARATIVO")
print("=" * 60)
print(f"{'Modelo / Configuração':<30} | {'Pureza Cluster':<15} | {'Acurácia':<10}")
print("-" * 60)

for nome, stats in resultados.items():
    purity_str = f"{stats['purity']:.2%}" if stats['purity'] != '-' else '-'
    print(f"{nome:<30} | {purity_str:<15} | {stats['acc']:.2%}")

print("=" * 60)