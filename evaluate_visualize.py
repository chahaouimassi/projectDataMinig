"""
Projet 19 : Efficacité Énergétique des Centres de Données
Visualisations et matrice de confusion pour l'analyse des cartes thermiques 2D.
"""

import os
import tempfile

# Configurer un répertoire de cache accessible pour Matplotlib
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from dataset_loader import CLASS_NAMES
from cnn_model import DatacenterThermalCNN

def plot_confusion_matrix(cm: np.ndarray, output_path: str = None):
    """Trace et sauvegarde la matrice de confusion normalisée."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if output_path is None:
        output_path = os.path.join(base_dir, "results", "confusion_matrix.png")
    plt.figure(figsize=(8, 6))
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar=True
    )
    plt.title("Matrice de Confusion Normalisée - CNN Cartes Thermiques", fontsize=12, fontweight='bold')
    plt.xlabel("Classe Prédite par le CNN", fontsize=11)
    plt.ylabel("Vraie Classe (ASHRAE)", fontsize=11)
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Matrice de confusion sauvegardée : {output_path}")

def plot_sample_thermal_predictions(
    model_path: str = None,
    data_path: str = None,
    output_path: str = None,
    num_samples: int = 4
):
    """
    Affiche des cartes thermiques 2D réelles comparées aux prédictions du CNN,
    avec le gradient de température en °C et les actions HVAC recommandées.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if model_path is None:
        model_path = os.path.join(base_dir, "models", "best_thermal_cnn.pth")
    if data_path is None:
        data_path = os.path.join(base_dir, "data", "datacenter_thermal_maps.npz")
    if output_path is None:
        output_path = os.path.join(base_dir, "results", "sample_thermal_predictions.png")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    model = DatacenterThermalCNN(in_channels=2, num_classes=4).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    norm_mean = checkpoint["norm_stats"]["mean"]
    norm_std = checkpoint["norm_stats"]["std"]
    
    loaded = np.load(data_path)
    maps = loaded["maps"]
    labels = loaded["labels"]
    
    # Choisir un échantillon par classe
    selected_indices = []
    for c in range(4):
        idx = np.where(labels == c)[0][0]
        selected_indices.append(idx)
        
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    
    actions_hvac = {
        0: "Action : Réduire climatisation (-30% énergie)",
        1: "Action : Maintenir consigne nominale (ASHRAE)",
        2: "Action : Augmenter flux d'air ciblé (+15%)",
        3: "Action : ALERTE MAXIMALE Climatisation 100%"
    }

    for col_idx, s_idx in enumerate(selected_indices):
        raw_map = maps[s_idx] # (2, 16, 16)
        true_label = labels[s_idx]
        
        # Normaliser pour inférence
        norm_input = (raw_map - norm_mean[0]) / norm_std[0]
        tensor_input = torch.tensor(norm_input, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            probs = model.predict_proba(tensor_input).cpu().numpy()[0]
            pred_class = int(np.argmax(probs))
            conf = probs[pred_class] * 100
            
        # Affichage Carte Température (Canal 0)
        temp_img = raw_map[0]
        im0 = axes[0, col_idx].imshow(temp_img, cmap="inferno", origin="lower")
        axes[0, col_idx].set_title(
            f"Vrai: {CLASS_NAMES[true_label]}\nPrédit: {CLASS_NAMES[pred_class]} ({conf:.1f}%)\nMax Temp: {temp_img.max():.1f}°C",
            fontsize=10,
            color="darkred" if pred_class >= 2 else "navy"
        )
        axes[0, col_idx].set_xlabel("Baie X (Serveurs)")
        axes[0, col_idx].set_ylabel("Hauteur U (Baie)")
        fig.colorbar(im0, ax=axes[0, col_idx], fraction=0.046, pad=0.04, label="Temp (°C)")
        
        # Affichage Carte Humidité (Canal 1)
        hum_img = raw_map[1]
        im1 = axes[1, col_idx].imshow(hum_img, cmap="YlGnBu", origin="lower")
        axes[1, col_idx].set_title(
            f"Humidité Moyenne: {hum_img.mean():.1f}%\n{actions_hvac[pred_class]}",
            fontsize=9,
            fontweight='bold',
            color="green" if pred_class <= 1 else "red"
        )
        axes[1, col_idx].set_xlabel("Baie X (Serveurs)")
        axes[1, col_idx].set_ylabel("Hauteur U (Baie)")
        fig.colorbar(im1, ax=axes[1, col_idx], fraction=0.046, pad=0.04, label="Humidité (% RH)")
        
    plt.suptitle("Analyse Spatiale 2D des Salles de Serveurs par CNN (Projet 19)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Exemples de prédictions enregistrés dans : {output_path}")

if __name__ == "__main__":
    if os.path.exists("models/best_thermal_cnn.pth") and os.path.exists("data/datacenter_thermal_maps.npz"):
        plot_sample_thermal_predictions()
