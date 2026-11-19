"""
Projet 19 : Efficacité Énergétique des Centres de Données
Module de chargement et de prétraitement des données pour le CNN.
Gère les cartes thermiques 2D (matrices Température + Humidité).
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

CLASS_NAMES = [
    "Optimal / Froid (<22°C)",
    "Nominal ASHRAE (22-27°C)",
    "Alerte Point Chaud (27-32°C)",
    "Surchauffe Critique (>32°C)"
]

class DatacenterThermalDataset(Dataset):
    """
    Dataset PyTorch pour les cartes thermiques 2D des baies de serveurs.
    Entrée : Tenseur de forme (C, H, W) où C=2 (0: Température °C, 1: Humidité % RH).
    Sortie : Classe de criticité thermique (0 à 3).
    """
    def __init__(self, data: np.ndarray, labels: np.ndarray, mean=None, std=None):
        self.labels = torch.tensor(labels, dtype=torch.long)
        
        # Calcul de la moyenne et de l'écart-type pour normalisation standard Z-score par canal
        if mean is None:
            self.mean = data.mean(axis=(0, 2, 3), keepdims=True)
            self.std = data.std(axis=(0, 2, 3), keepdims=True) + 1e-7
        else:
            self.mean = mean
            self.std = std
            
        normalized_data = (data - self.mean) / self.std
        self.data = torch.tensor(normalized_data, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def get_dataloaders(
    data_path: str = None,
    batch_size: int = 32,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
):
    """
    Charge les données, effectue une division stratifiée Train / Validation / Test
    et retourne les DataLoaders PyTorch normalisés.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if data_path is None:
        data_path = os.path.join(base_dir, "data", "datacenter_thermal_maps.npz")
        
    if not os.path.exists(data_path):
        from generate_dataset import save_dataset
        save_dataset(os.path.dirname(data_path))
        
    loaded = np.load(data_path)
    maps = loaded["maps"]      # Shape: (N, 2, H, W)
    labels = loaded["labels"]  # Shape: (N,)
    
    # 1. Division Train+Val / Test (Stratifiée)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        maps, labels, test_size=test_size, stratify=labels, random_state=random_state
    )
    
    # 2. Division Train / Val
    val_ratio_adjusted = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio_adjusted, stratify=y_train_val, random_state=random_state
    )
    
    # 3. Calcul des statistiques de normalisation sur le jeu d'entraînement uniquement
    train_mean = X_train.mean(axis=(0, 2, 3), keepdims=True)
    train_std = X_train.std(axis=(0, 2, 3), keepdims=True) + 1e-7
    
    # 4. Création des datasets
    train_dataset = DatacenterThermalDataset(X_train, y_train, mean=train_mean, std=train_std)
    val_dataset = DatacenterThermalDataset(X_val, y_val, mean=train_mean, std=train_std)
    test_dataset = DatacenterThermalDataset(X_test, y_test, mean=train_mean, std=train_std)
    
    # 5. Création des DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    norm_stats = {"mean": train_mean, "std": train_std}
    
    return train_loader, val_loader, test_loader, norm_stats
