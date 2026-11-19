"""
Projet 19 : Efficacité Énergétique des Centres de Données
Architecture CNN 2D pour l'analyse des cartes thermiques des baies de serveurs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DatacenterThermalCNN(nn.Module):
    """
    Réseau de neurones convolutif 2D (CNN) spécialisé dans la détection
    d'anomalies et l'évaluation de la criticité thermique spatiale des baies.
    
    Entrée : Tenseur de dimension (B, 2, H, W)
      - Canal 0 : Température (°C)
      - Canal 1 : Humidité (% RH)
    
    Sortie : Logits pour 4 classes de criticité thermique.
    """
    def __init__(self, in_channels: int = 2, num_classes: int = 4):
        super(DatacenterThermalCNN, self).__init__()
        
        # Bloc 1 : Extraction des caractéristiques locales (gradients thermiques locaux)
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 16x16 -> 8x8
        )
        
        # Bloc 2 : Détection des panaches thermiques et flux d'air
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 8x8 -> 4x4
        )
        
        # Bloc 3 : Représentation globale de la salle de serveurs
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2))          # Réduit à 2x2
        )
        
        # Tête de classification dense avec régularisation Dropout
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.35),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block1(x)
        out = self.block2(out)
        out = self.block3(out)
        logits = self.classifier(out)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Retourne les probabilités Softmax de chaque classe."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

if __name__ == "__main__":
    # Test unitaire de forme
    model = DatacenterThermalCNN(in_channels=2, num_classes=4)
    dummy_input = torch.randn(8, 2, 16, 16)
    output = model(dummy_input)
    print(f"Modèle initialisé avec succès !")
    print(f"Entrée : {dummy_input.shape} -> Sortie Logits : {output.shape}")
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Nombre de paramètres entraînables : {total_params:,}")
