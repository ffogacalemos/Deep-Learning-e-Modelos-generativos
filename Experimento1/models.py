# =========================================================
# models.py
# Contém apenas definições de ARQUITETURA CNN e cGANs
# Para cGANS utiliza uma MLP
# (nenhum treinamento aqui)
# =========================================================

# Importa o PyTorch base
import torch

# Importa o módulo de redes neurais
import torch.nn as nn

# =========================================================
# CNN CLASSIFICADORA PARA MNIST
# =========================================================
# Em models.py

class CNNClassifier(nn.Module):
    def __init__(self, filter_config=[32, 64]):
        """
        filter_config: Lista contendo o número de filtros para cada camada.
                       Ex: [32] (1 camada) ou [32, 64, 128] (3 camadas)
        """
        super().__init__()

        layers = []
        in_channels = 1  # MNIST é preto e branco

        # Cria as camadas convolucionais dinamicamente baseadas na lista
        for out_channels in filter_config:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))
            in_channels = out_channels  # A saída desta vira a entrada da próxima

        self.features = nn.Sequential(*layers)

        # Calcula automaticamente o tamanho do vetor achatado (flatten)
        # Passamos uma imagem "dummy" pela rede de features para ver o tamanho
        dummy_input = torch.zeros(1, 1, 28, 28)
        dummy_output = self.features(dummy_input)
        flatten_size = dummy_output.view(1, -1).size(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_size, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# =========================================================
# GERADOR CONDICIONAL (cGAN)
# =========================================================
class ConditionalGenerator(nn.Module):
    """
    Gerador da cGAN:
    Entrada:
      - vetor de ruído z
      - rótulo y
    Saída:
      - imagem 28x28 condicionada ao rótulo
    """

    def __init__(self, z_dim=100, n_classes=10):
        super().__init__()

        # Embedding transforma rótulos em vetores
        self.label_emb = nn.Embedding(
            num_embeddings=n_classes,
            embedding_dim=n_classes
        )

        # Rede totalmente conectada (MLP)
        self.net = nn.Sequential(

            # Entrada: ruído + rótulo
            nn.Linear(z_dim + n_classes, 256),

            nn.ReLU(),

            nn.Linear(256, 512),

            nn.ReLU(),

            # Saída: 28*28 pixels
            nn.Linear(512, 784),

            # Tanh → compatível com normalização [-1, 1]
            nn.Tanh()
        )

    def forward(self, z, y):
        """
        Forward do gerador
        """

        # Converte rótulo inteiro em vetor embedding
        y_emb = self.label_emb(y)

        # Concatena ruído e rótulo
        x = torch.cat([z, y_emb], dim=1)

        # Gera imagem e reorganiza para formato 2D
        img = self.net(x).view(-1, 1, 28, 28)

        return img


# =========================================================
# DISCRIMINADOR CONDICIONAL (cGAN)
# =========================================================
class ConditionalDiscriminator(nn.Module):
    """
    Discriminador da cGAN:
    Entrada:
      - imagem
      - rótulo
    Saída:
      - probabilidade de ser real
    """

    def __init__(self, n_classes=10):
        super().__init__()

        # Embedding do rótulo no espaço da imagem
        self.label_emb = nn.Embedding(
            num_embeddings=n_classes,
            embedding_dim=784
        )

        # Rede discriminadora - MLP
        self.net = nn.Sequential(

            nn.Linear(784 * 2, 512), #tamanho da imagem x (dados + classe)
                                      #vetor de classe codificado como 784 valores
            nn.LeakyReLU(0.2),

            nn.Linear(512, 256),

            nn.LeakyReLU(0.2),

            nn.Linear(256, 1),

            # Saída probabilística
            nn.Sigmoid()
        )

    def forward(self, x, y):
        """
        Forward do discriminador
        """

        # Achata imagem
        x = x.view(x.size(0), -1)

        # Embedding do rótulo
        y_emb = self.label_emb(y)

        # Concatena imagem + rótulo
        d_input = torch.cat([x, y_emb], dim=1)

        # Classificação real/fake
        out = self.net(d_input)

        return out
