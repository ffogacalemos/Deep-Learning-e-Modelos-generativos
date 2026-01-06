# ==========================================================
# IMPORTS
# ==========================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import numpy as np
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ==========================================================
# CONFIGURAÇÕES GERAIS
# ==========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Executando em: {device}")

batch_size = 128
epochs_cnn = 5  # Reduzido para agilidade
epochs_ae = 10  # Reduzido para agilidade
num_classes = 10

# Lista de dimensões latentes para testar (Trade-off compressão)
# Original (28x28) = 784 features
# CNN Feature map = 3136 features
latent_dims_list = [16, 32, 64, 128]


# ==========================================================
# 1. CNN (BASELINE)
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


# ==========================================================
# 2. AUTOENCODER PARAMETRIZÁVEL
# ==========================================================
class Autoencoder(nn.Module):
    """
    Autoencoder com dimensões configuráveis
    """

    def __init__(self, input_dim=784, hidden_dim=256, latent_dim=64):
        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)  # Camada de compressão
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


# ==========================================================
# FUNÇÕES DE TREINAMENTO E EXTRAÇÃO
# ==========================================================
def train_model(model, loader, optimizer, criterion, model_type="CNN"):
    model.train()
    total_loss = 0
    for x, y in loader:
        x = x.to(device)

        if model_type == "AE":
            # Autoencoder: entrada = alvo (flattened)
            x = x.view(x.size(0), -1)
            output = model(x)
            loss = criterion(output, x)
        else:
            # CNN: entrada = imagem, alvo = rótulo
            y = y.to(device)
            output = model(x)
            loss = criterion(output, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def extract_features(model, loader, model_type="CNN"):
    model.eval()
    X, y = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            if model_type == "AE":
                flat_imgs = images.view(images.size(0), -1)
                feats = model.encoder(flat_imgs)
            else:
                feats = model(images, return_features=True)

            X.append(feats.cpu().numpy())
            y.append(labels.numpy())
    return np.vstack(X), np.hstack(y)


# ==========================================================
# PREPARAÇÃO DOS DADOS
# ==========================================================
transform = transforms.ToTensor()
train_data = datasets.MNIST("data", train=True, download=True, transform=transform)
test_data = datasets.MNIST("data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

results = []

# ==========================================================
# 1. EXECUÇÃO BASELINE (CNN)
# ==========================================================
print("\n=== [1/2] Treinando Baseline (CNN) ===")
cnn = CNNFeatureExtractor().to(device)
opt_cnn = torch.optim.Adam(cnn.parameters(), lr=1e-3)
crit_cnn = nn.CrossEntropyLoss()

for ep in range(epochs_cnn):
    loss = train_model(cnn, train_loader, opt_cnn, crit_cnn, "CNN")
    print(f"CNN Epoch {ep + 1} | Loss: {loss:.4f}")

# Extrai features da CNN
X_train_cnn, y_train = extract_features(cnn, train_loader, "CNN")
X_test_cnn, y_test = extract_features(cnn, test_loader, "CNN")

# Classifica usando features da CNN
print("Treinando classificadores na CNN...")
mlp_base = MLPClassifier(hidden_layer_sizes=(128,), max_iter=200).fit(X_train_cnn, y_train)
acc_mlp_cnn = accuracy_score(y_test, mlp_base.predict(X_test_cnn))

svm_base = SVC(kernel="rbf").fit(X_train_cnn, y_train)
acc_svm_cnn = accuracy_score(y_test, svm_base.predict(X_test_cnn))

results.append({
    "Config": "CNN (Baseline)",
    "Dim": X_train_cnn.shape[1],
    "MLP Acc": acc_mlp_cnn,
    "SVM Acc": acc_svm_cnn
})

# ==========================================================
# 2. EXPERIMENTOS COM AUTOENCODER (VARIANDO DIMENSÃO)
# ==========================================================
print("\n=== [2/2] Experimentos com Autoencoder (Varying Latent Dim) ===")

for dim in latent_dims_list:
    print(f"\n---> Testando Latent Dimension: {dim}")

    # Instancia AE com a dimensão atual e hidden layer fixo em 256
    # (Poderia variar hidden_dim aqui também se desejado)
    ae = Autoencoder(input_dim=784, hidden_dim=256, latent_dim=dim).to(device)

    opt_ae = torch.optim.Adam(ae.parameters(), lr=1e-3)
    crit_ae = nn.MSELoss()

    # Treina AE
    for ep in range(epochs_ae):
        loss = train_model(ae, train_loader, opt_ae, crit_ae, "AE")
        if (ep + 1) % 5 == 0:
            print(f"   AE (dim={dim}) Epoch {ep + 1} | Recon Loss: {loss:.4f}")

    # Extrai features (código latente z)
    X_train_ae, _ = extract_features(ae, train_loader, "AE")
    X_test_ae, _ = extract_features(ae, test_loader, "AE")

    # Treina MLP sobre o código latente
    mlp_ae = MLPClassifier(hidden_layer_sizes=(128,), max_iter=200)
    mlp_ae.fit(X_train_ae, y_train)
    acc_mlp = accuracy_score(y_test, mlp_ae.predict(X_test_ae))

    # Treina SVM sobre o código latente
    svm_ae = SVC(kernel="rbf")
    svm_ae.fit(X_train_ae, y_train)
    acc_svm = accuracy_score(y_test, svm_ae.predict(X_test_ae))

    results.append({
        "Config": "Autoencoder",
        "Dim": dim,
        "MLP Acc": acc_mlp,
        "SVM Acc": acc_svm
    })

# ==========================================================
# RESUMO FINAL
# ==========================================================
print("\n" + "=" * 60)
print("RESUMO DE TRADE-OFF: COMPRESSÃO vs DESEMPENHO")
print("=" * 60)
print(f"{'Modelo':<15} | {'Dimensão (z)':<15} | {'MLP Acc':<10} | {'SVM Acc':<10}")
print("-" * 60)

for res in results:
    dim_str = str(res['Dim'])
    print(f"{res['Config']:<15} | {dim_str:<15} | {res['MLP Acc']:.2%}   | {res['SVM Acc']:.2%}")

print("=" * 60)
print("Nota: Dimensão original = 784. Dimensão features CNN = 3136.")