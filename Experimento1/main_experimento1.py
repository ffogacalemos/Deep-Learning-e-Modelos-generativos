# =========================================================
# main_experimento1.py
# Script principal experimento 1 e
# 1) CARREGA OS DADOS
# 2) TREINA UMA CNN SOBRE DAOOS REAIS
# 3) TESTA A CNN SOBRE DADOS REAIS
# =========================================================

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

# Importa modelos
from models import (
    CNNClassifier,
    ConditionalGenerator,
    ConditionalDiscriminator
)

# Importa rotinas de treinamento
from training import (
    train_classifier,
    train_cgan,
    plot_confusion,
    compute_statistics,
    calculate_fid
)

# =========================================================
# CONFIGURAÇÃO
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

# =========================================================
# DATASET MNIST
# =========================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST(
    "./data", train=True, download=True, transform=transform
)

test_dataset = datasets.MNIST(
    "./data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# =========================================================
# TREINAMENTO DE UMA CNN COM DADOS REAIS
# =========================================================
# Lista de arquiteturas para testar (Variando camadas e filtros)
arquiteturas = [
    [32],  # 1 camada conv
    [32, 64],  # 2 camadas conv (Original)
    [16, 32, 64],  # 3 camadas conv (começando com menos filtros)
    [64, 128]  # 2 camadas, mas mais robusta
]

# Lista de taxas de aprendizado para testar
taxas_aprendizado = [1e-2, 1e-3, 1e-4]

resultados = []

print("=== INICIANDO EXPERIMENTOS ===")

for arq in arquiteturas:
    for lr in taxas_aprendizado:

        print(f"\n---> Testando Arq: {arq} com LR: {lr}")

        # 1. Instancia o modelo com a arquitetura da vez
        cnn = CNNClassifier(filter_config=arq).to(device)

        # 2. Treina passando o LR da vez
        loss_final = train_classifier(cnn, train_loader, device, epochs=3, lr=lr)

        # 3. Opcional: Avaliar acurácia no teste (snippet simplificado)
        cnn.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                preds = cnn(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        acc = correct / total

        print(f"Resultado: Acurácia Teste: {acc:.2%}")

        # Guarda resultados
        resultados.append({
            "arquitetura": str(arq),
            "lr": lr,
            "loss_final": loss_final,
            "acuracia": acc
        })

# =========================================================
# EXIBIR MELHOR RESULTADO
# =========================================================
# Ordena por acurácia decrescente
resultados.sort(key=lambda x: x['acuracia'], reverse=True)

print("\n=== RESUMO ===")
for res in resultados:
    print(
        f"Arq: {res['arquitetura']:<15} | LR: {res['lr']} | Acc: {res['acuracia']:.2%} | Loss: {res['loss_final']:.4f}")


