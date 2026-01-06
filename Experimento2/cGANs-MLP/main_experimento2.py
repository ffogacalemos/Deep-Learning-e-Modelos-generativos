# =========================================================
# main_experimento2.py
# Script principal para experimento de Data Augmentation com cGAN
# =========================================================

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from torchvision import datasets, transforms

# Importa modelos (do arquivo models.py enviado)
from models import (
    CNNClassifier,
    ConditionalGenerator,
    ConditionalDiscriminator
)

# Importa rotinas de treinamento (do arquivo training.py enviado)
from training import (
    train_classifier,
    train_cgan,
    compute_statistics,
    calculate_fid
)


# =========================================================
# FUNÇÃO AUXILIAR: AVALIAÇÃO DE ACURÁCIA
# =========================================================
def evaluate_accuracy(model, loader, device):
    """Calcula a acurácia do modelo no conjunto de dados"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100 * correct / total


# =========================================================
# CONFIGURAÇÃO GERAL
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
print(f"Executando em: {device}")

BATCH_SIZE = 128
EPOCHS_CNN = 5  # Épocas para a CNN (pode aumentar se necessário)
EPOCHS_GAN = 20  # Épocas para a GAN

# Preparação dos Dados
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Dicionário para guardar resultados
resultados = {}

# =========================================================
# 1. BASELINE: CNN SOMENTE COM DADOS REAIS
# =========================================================
print("\n=== [1/4] Treinando Baseline (Apenas Dados Reais) ===")
cnn_real = CNNClassifier().to(device)
train_classifier(cnn_real, train_loader, device, epochs=EPOCHS_CNN)

acc_real = evaluate_accuracy(cnn_real, test_loader, device)
resultados['Baseline (Real)'] = acc_real
print(f"Acurácia Baseline: {acc_real:.2f}%")

# =========================================================
# 2. TREINAMENTO DA cGAN
# =========================================================
print("\n=== [2/4] Treinando cGAN (Gerador de Dados Sintéticos) ===")
G = ConditionalGenerator().to(device)
D = ConditionalDiscriminator().to(device)

train_cgan(G, D, train_loader, device, epochs=EPOCHS_GAN)

# =========================================================
# 3. CÁLCULO DO FID (QUALIDADE DAS IMAGENS)
# =========================================================
print("\n=== [3/4] Calculando FID ===")
# Usa a CNN baseline como extrator de features
feature_extractor = cnn_real.features

# Em main_experimento2.py

from torch.utils.data import Dataset  # <--- Certifique-se de importar isso


# 1. Adicione esta classe para forçar o rótulo a ser INT
class CustomSyntheticDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # O segredo está aqui: int(self.labels[idx])
        # Isso garante compatibilidade com o MNIST original
        return self.images[idx], int(self.labels[idx])


# 2. Atualize a função que gera os dados
def generate_fake_data(generator, n_samples):
    generator.eval()
    z = torch.randn(n_samples, 100, device=device)
    labels = torch.randint(0, 10, (n_samples,), device=device)

    with torch.no_grad():
        imgs = generator(z, labels)

    # Substitua TensorDataset pela classe personalizada
    return CustomSyntheticDataset(imgs.cpu(), labels.cpu())

# Dataset fake para FID
fid_fake_dataset = generate_fake_data(G, n_samples=10000)
fid_loader = DataLoader(fid_fake_dataset, batch_size=BATCH_SIZE)

# Extrai estatísticas (Feature Matching)
mu_real, sigma_real = compute_statistics(train_loader, feature_extractor, device)
mu_fake, sigma_fake = compute_statistics(fid_loader, feature_extractor, device)

fid_score = calculate_fid(mu_real, sigma_real, mu_fake, sigma_fake)
print(f"FID Score: {fid_score:.2f}")

# =========================================================
# 4. EXPERIMENTO: VARIANDO PROPORÇÃO DE SINTÉTICOS
# =========================================================
print("\n=== [4/4] Treinando com Aumento de Dados Sintéticos ===")

proporcoes = [0.10, 0.30, 0.50]  # 10%, 30%, 50%

for prop in proporcoes:
    # Calcula quantidade de dados a gerar
    n_sinteticos = int(len(train_dataset) * prop)
    print(f"\n---> Adicionando {int(prop * 100)}% de dados sintéticos ({n_sinteticos} imagens)")

    # Gera dados sintéticos
    fake_subset = generate_fake_data(G, n_samples=n_sinteticos)

    # Cria dataset combinado (Real + Fake)
    dataset_combinado = ConcatDataset([train_dataset, fake_subset])
    loader_combinado = DataLoader(dataset_combinado, batch_size=BATCH_SIZE, shuffle=True)

    # Treina uma NOVA CNN do zero
    cnn_aug = CNNClassifier().to(device)
    train_classifier(cnn_aug, loader_combinado, device, epochs=EPOCHS_CNN)

    # Avalia
    acc_aug = evaluate_accuracy(cnn_aug, test_loader, device)
    resultados[f'Real + {int(prop * 100)}% Fake'] = acc_aug
    print(f"Acurácia: {acc_aug:.2f}%")

# =========================================================
# EXIBIÇÃO FINAL DOS RESULTADOS
# =========================================================
print("\n" + "=" * 45)
print("RESUMO DOS EXPERIMENTOS")
print("=" * 45)
print(f"Qualidade do Gerador (FID): {fid_score:.2f} (Quanto menor, melhor)")
print("-" * 45)
print(f"{'Cenário':<25} | {'Acurácia no Teste':<15}")
print("-" * 45)
for cenario, acc in resultados.items():
    print(f"{cenario:<25} | {acc:.2f}%")
print("=" * 45)