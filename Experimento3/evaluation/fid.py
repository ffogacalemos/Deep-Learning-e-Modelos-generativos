import torch
import numpy as np
from scipy import linalg

def extract_features(model, dataloader, device):
    """
    Extrai features intermediárias de uma CNN para cálculo do FID

    Parâmetros:
    - model: CNN treinada (usada como extrator)
    - dataloader: DataLoader (real ou fake)
    - device: cpu ou cuda

    Retorno:
    - features: array numpy (N, D)
    """

    model.eval()               # modo avaliação
    features = []              # lista para armazenar features

    with torch.no_grad():      # desativa gradientes
        for images, _ in dataloader:
            images = images.to(device)

            # Forward apenas até a camada convolucional
            x = model.conv1(images)
            x = torch.relu(x)
            x = torch.max_pool2d(x, 2)

            x = model.conv2(x)
            x = torch.relu(x)
            x = torch.max_pool2d(x, 2)

            # Flatten das features
            x = x.view(x.size(0), -1)

            features.append(x.cpu().numpy())

    # Concatena todos os batches
    features = np.concatenate(features, axis=0)
    return features


def compute_statistics(features):
    """
    Calcula média e covariância das features

    Parâmetros:
    - features: array (N, D)

    Retorno:
    - mu: média (D,)
    - sigma: covariância (D, D)
    """

    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)

    return mu, sigma


# Em training.py

def calculate_fid(mu1, sigma1, mu2, sigma2):
    """
    Calcula Fréchet Inception Distance (FID) com tratamento numérico
    """
    diff = mu1 - mu2

    # Calcula o produto das covariâncias
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)

    # --- CORREÇÃO DE ESTABILIDADE ---
    # Se a matriz for singular ou tiver valores infinitos, adiciona ruído (epsilon)
    if not np.isfinite(covmean).all():
        print("FID Warning: Matriz singular detectada. Adicionando epsilon para estabilidade.")
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Correção para números complexos (erros de ponto flutuante)
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            # print(f"Imaginary component {m}") # Debug opcional
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)

    return fid
