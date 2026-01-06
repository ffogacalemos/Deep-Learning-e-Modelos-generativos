import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from torchvision import datasets, transforms

# Importa modelos
from models.cnn import CNNClassifier
from models.caae_encoder import CAAEEncoder
from models.caae_decoder import CAAEDecoder
from models.caae_discriminator import CAAEDiscriminator

# Importa rotinas de treinamento
from training.train_cnn import train_cnn
from training.train_caae import train_caae

# Importa avaliação
from evaluation.fid import extract_features, compute_statistics, calculate_fid


# =========================================================
# FUNÇÃO AUXILIAR: AVALIAÇÃO DE ACURÁCIA
# =========================================================
def evaluate_accuracy(model, loader, device):
    """Calcula a acurácia (0-100%) no conjunto de teste"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total


# No início do arquivo, certifique-se de importar Dataset
from torch.utils.data import Dataset, DataLoader, TensorDataset, ConcatDataset


# ---------------------------------------------------------
# CLASSE PERSONALIZADA PARA CORRIGIR O ERRO DE TIPO (INT vs TENSOR)
# ---------------------------------------------------------
class CustomSyntheticDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # AQUI ESTÁ A CORREÇÃO:
        # Converte o rótulo (que é Tensor) para int, igual ao MNIST original
        return self.images[idx], int(self.labels[idx])


# ---------------------------------------------------------
# FUNÇÃO ATUALIZADA: GERAR DADOS SINTÉTICOS
# ---------------------------------------------------------
def generate_fake_dataset(decoder, n_samples, z_dim, device):
    decoder.eval()
    z = torch.randn(n_samples, z_dim, device=device)
    labels = torch.randint(0, 10, (n_samples,), device=device)

    with torch.no_grad():
        images = decoder(z, labels)

    # Retorna o Dataset personalizado em vez de TensorDataset
    return CustomSyntheticDataset(images.cpu(), labels.cpu())


# =========================================================
# CONFIGURAÇÃO GERAL
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Executando em: {device}")

BATCH_SIZE = 128
EPOCHS_CNN = 5  # Rápido para teste (aumente para 10+ em produção)
EPOCHS_CAAE = 15  # Treinamento do Autoencoder

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Carrega Datasets
train_data = datasets.MNIST("data", train=True, download=True, transform=transform)
test_data = datasets.MNIST("data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

# Tabela de Resultados
resultados = []

# =========================================================
# 1. BASELINE: CNN SOMENTE COM DADOS REAIS
# =========================================================
print("\n[Baseline] Treinando CNN apenas com dados reais...")
cnn_real = CNNClassifier().to(device)
train_cnn(cnn_real, train_loader, device, epochs=EPOCHS_CNN)
acc_baseline = evaluate_accuracy(cnn_real, test_loader, device)
print(f"Acurácia Baseline: {acc_baseline:.2f}%")

# Usaremos essa CNN como extratora de features para o FID
feature_extractor = cnn_real

# =========================================================
# 2. EXPERIMENTOS: VARIANDO ESPAÇO LATENTE (z_dim)
# =========================================================
# Lista de dimensões para testar
z_dims_list = [20, 100]

# Lista de proporções de dados sintéticos para misturar
proportions = [0.10, 0.30, 0.50]

for z_dim in z_dims_list:
    print(f"\n" + "=" * 50)
    print(f"INICIANDO EXPERIMENTO COM Z_DIM = {z_dim}")
    print("=" * 50)

    # -----------------------------------------------------
    # 2.1 Treinar cAAE com a dimensão atual
    # -----------------------------------------------------
    print(f"Treinando cAAE (z={z_dim})...")
    E = CAAEEncoder(z_dim=z_dim).to(device)
    D = CAAEDecoder(z_dim=z_dim, n_classes=10).to(device)
    C = CAAEDiscriminator(z_dim=z_dim).to(device)

    train_caae(E, D, C, train_loader, device, epochs=EPOCHS_CAAE)

    # -----------------------------------------------------
    # 2.2 Calcular FID (Qualidade da geração)
    # -----------------------------------------------------
    print("Calculando FID...")
    # Gera 10k imagens para cálculo estatístico robusto
    fid_dataset = generate_fake_dataset(D, 10000, z_dim, device)
    fid_loader = DataLoader(fid_dataset, batch_size=BATCH_SIZE)

    # Extrai features
    real_feat = extract_features(feature_extractor, train_loader, device)
    fake_feat = extract_features(feature_extractor, fid_loader, device)

    # Calcula estatísticas
    mu_r, sig_r = compute_statistics(real_feat)
    mu_f, sig_f = compute_statistics(fake_feat)

    fid_value = calculate_fid(mu_r, sig_r, mu_f, sig_f)
    print(f"FID Score (z={z_dim}): {fid_value:.2f}")

    # -----------------------------------------------------
    # 2.3 Treinar CNN com mistura de dados (Real + Sintético)
    # -----------------------------------------------------
    for prop in proportions:
        n_synthetic = int(len(train_data) * prop)
        print(f"\n---> Misturando {int(prop * 100)}% de dados sintéticos ({n_synthetic} imgs)")

        # Gera dataset sintético específico para o aumento
        aug_dataset = generate_fake_dataset(D, n_synthetic, z_dim, device)

        # Concatena Real + Sintético
        combined_dataset = ConcatDataset([train_data, aug_dataset])
        combined_loader = DataLoader(combined_dataset, batch_size=BATCH_SIZE, shuffle=True)

        # Treina nova CNN do zero
        cnn_aug = CNNClassifier().to(device)
        train_cnn(cnn_aug, combined_loader, device, epochs=EPOCHS_CNN)

        # Avalia
        acc_aug = evaluate_accuracy(cnn_aug, test_loader, device)

        # Salva resultados
        resultados.append({
            "z_dim": z_dim,
            "fid": fid_value,
            "prop": f"{int(prop * 100)}%",
            "acc": acc_aug
        })

# =========================================================
# EXIBIÇÃO DOS RESULTADOS FINAIS
# =========================================================
print("\n" + "=" * 65)
print(f"RESUMO FINAL (Baseline Real: {acc_baseline:.2f}%)")
print("=" * 65)
print(f"{'Z-Dim':<10} | {'FID':<10} | {'% Sintético':<15} | {'Acurácia Final':<15}")
print("-" * 65)

for res in resultados:
    print(f"{res['z_dim']:<10} | {res['fid']:<10.2f} | {res['prop']:<15} | {res['acc']:.2f}%")
print("=" * 65)