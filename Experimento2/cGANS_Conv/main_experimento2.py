import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset

# ======================
# Importação dos módulos
# ======================
from models.cnn import CNNClassifier
from models.cgan_generator import CGANGenerator
from models.cgan_discriminator import CGANDiscriminator

from training.train_cnn import train_cnn
from training.train_cgan import train_cgan
from torch.utils.data import Dataset

from evaluation.confusion_matrix import plot_confusion_matrix
from evaluation.fid import extract_features, compute_statistics, calculate_fid

from torch.utils.data import Dataset # Certifique-se de importar Dataset

# --- Adicione esta classe antes ou depois das configurações ---
class CustomSyntheticDataset(Dataset):
    """
    Dataset personalizado para garantir que o label seja retornado como int
    (compatível com o dataset MNIST original do PyTorch)
    """
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Retorna imagem (Tensor) e rótulo (int)
        return self.images[idx], int(self.labels[idx])

# ======================
# Função Auxiliar: Acurácia
# ======================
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


# ======================
# Configurações
# ======================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Dispositivo: {device}")

batch_size = 128
z_dim = 100
epochs_cnn = 10  # Epocas para cada CNN
epochs_gan = 20  # Epocas para a GAN (aumentado para melhor qualidade)

# Transformação (normalização [-1, 1])
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Carregamento do MNIST
train_dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Dicionário para armazenar resultados
resultados = {}

# ==========================================================
# 1. Baseline: CNN treinada apenas com dados REAIS
# ==========================================================
print("\n[1/4] Treinando Baseline (100% Real)...")
cnn_real = CNNClassifier().to(device)
train_cnn(cnn_real, train_loader, device, epochs=epochs_cnn)
acc_real = evaluate_accuracy(cnn_real, test_loader, device)
resultados['Real (Baseline)'] = acc_real
print(f"Acurácia Baseline: {acc_real:.2f}%")

# ==========================================================
# 2. Treinamento da cGAN
# ==========================================================
print("\n[2/4] Treinando cGAN...")
G = CGANGenerator(z_dim=z_dim).to(device)
D = CGANDiscriminator().to(device)
train_cgan(G, D, train_loader, device, epochs=epochs_gan, z_dim=z_dim)

# ==========================================================
# 3. Avaliação FID (Qualidade da Imagem)
# ==========================================================
print("\n[3/4] Calculando FID...")
# Usa a CNN baseline como extrator de features
real_features = extract_features(cnn_real, train_loader, device)


# Gera uma amostra de imagens fake para cálculo do FID (tamanho igual ao teste)
def generate_fake_data(generator, n_samples):
    generator.eval()
    z = torch.randn(n_samples, 100, device=device)  # z_dim fixo em 100 aqui
    labels = torch.randint(0, 10, (n_samples,), device=device)

    with torch.no_grad():
        imgs = generator(z, labels)

    # IMPORTANTE: Usamos a classe personalizada em vez de TensorDataset
    return CustomSyntheticDataset(imgs.cpu(), labels.cpu())

# Dataset temporário para FID
fid_dataset = generate_fake_data(G, n_samples=10000)
fid_loader = DataLoader(fid_dataset, batch_size=batch_size)
fake_features = extract_features(cnn_real, fid_loader, device)

mu_real, sigma_real = compute_statistics(real_features)
mu_fake, sigma_fake = compute_statistics(fake_features)
fid_value = calculate_fid(mu_real, sigma_real, mu_fake, sigma_fake)
print(f"FID Score: {fid_value:.2f}")

# ==========================================================
# 4. Experimento: Variando Proporção de Dados Sintéticos
# ==========================================================
print("\n[4/4] Treinando com Aumento de Dados Sintéticos...")

proportions = [0.10, 0.30, 0.50]  # 10%, 30%, 50%

for p in proportions:
    # Calcula quantos dados sintéticos gerar
    n_synthetic = int(len(train_dataset) * p)
    print(f"\n---> Proporção {p * 100}%: Adicionando {n_synthetic} imagens sintéticas")

    # Gera o dataset sintético
    fake_subset = generate_fake_data(G, n_samples=n_synthetic)

    # Combina Real + Sintético
    combined_dataset = ConcatDataset([train_dataset, fake_subset])
    combined_loader = DataLoader(combined_dataset, batch_size=batch_size, shuffle=True)

    # Treina uma NOVA CNN do zero
    cnn_aug = CNNClassifier().to(device)
    train_cnn(cnn_aug, combined_loader, device, epochs=epochs_cnn)

    # Avalia
    acc_aug = evaluate_accuracy(cnn_aug, test_loader, device)
    resultados[f'Real + {int(p * 100)}% Fake'] = acc_aug
    print(f"Acurácia (Real + {int(p * 100)}% Fake): {acc_aug:.2f}%")

# ==========================================================
# Resumo Final
# ==========================================================
print("\n" + "=" * 40)
print("RESUMO DOS RESULTADOS")
print("=" * 40)
print(f"Qualidade das Imagens (FID): {fid_value:.2f}")
print("-" * 40)
print(f"{'Dataset':<20} | {'Acurácia':<10}")
print("-" * 40)
for nome, acc in resultados.items():
    print(f"{nome:<20} | {acc:.2f}%")
print("=" * 40)