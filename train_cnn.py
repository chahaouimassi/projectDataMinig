"""
Projet 19 : Efficacité Énergétique des Centres de Données
Entraînement complet du modèle CNN avec validation croisée, métriques avancées
et sauvegarde du meilleur modèle.
"""

import os
import tempfile

# Configurer un répertoire de cache accessible pour Matplotlib
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))

import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

from dataset_loader import get_dataloaders, CLASS_NAMES
from cnn_model import DatacenterThermalCNN

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data).item()
            total += labels.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_labels)

def train_thermal_cnn(
    data_path: str = None,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 0.001,
    patience: int = 6,
    output_dir: str = None,
    results_dir: str = None
):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if data_path is None:
        data_path = os.path.join(base_dir, "data", "datacenter_thermal_maps.npz")
    if output_dir is None:
        output_dir = os.path.join(base_dir, "models")
    if results_dir is None:
        results_dir = os.path.join(base_dir, "results")

    set_seed(42)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du périphérique de calcul : {device}")
    
    # 1. Chargement des données
    train_loader, val_loader, test_loader, norm_stats = get_dataloaders(
        data_path=data_path,
        batch_size=batch_size
    )
    print(f"Données prêtes : Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}, Test={len(test_loader.dataset)}")
    
    # 2. Modèle, Optimiseur et Fonction de Perte
    model = DatacenterThermalCNN(in_channels=2, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    
    # 3. Boucle d'entraînement
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    epochs_no_improve = 0
    best_model_path = os.path.join(output_dir, "best_thermal_cnn.pth")
    
    start_time = time.time()
    print("\n--- Début de l'entraînement du modèle CNN ---")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        
        scheduler.step(val_acc)
        
        print(f"Époque [{epoch:02d}/{epochs:02d}] | "
              f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc*100:.2f}%")
        
        # Sauvegarde du meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_accuracy": val_acc,
                "norm_stats": norm_stats,
                "class_names": CLASS_NAMES,
                "epoch": epoch
            }, best_model_path)
            print(f"  -> Nouveau meilleur modèle sauvegardé ! (Validation Acc: {val_acc*100:.2f}%)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n[Early Stopping] Arrêt anticipé à l'époque {epoch}. Pas d'amélioration depuis {patience} époques.")
                break
                
    elapsed = time.time() - start_time
    print(f"\nEntraînement terminé en {elapsed:.1f}s. Meilleure précision validation : {best_val_acc*100:.2f}%")
    
    # 4. Évaluation sur l'ensemble de Test avec le meilleur modèle
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    print("\n==================================================")
    print(f"   RÉSULTATS SUR LE JEU DE TEST (INÉDIT)")
    print(f"   Précision Globale (Test Accuracy) : {test_acc*100:.2f}%")
    print(f"   Perte (Test Loss)                 : {test_loss:.4f}")
    print("==================================================\n")
    
    print("Rapport de classification détaillé :")
    report = classification_report(test_labels, test_preds, target_names=CLASS_NAMES, digits=4)
    print(report)
    
    cm = confusion_matrix(test_labels, test_preds)
    
    # 5. Sauvegarde des courbes d'apprentissage
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss", color="royalblue", lw=2)
    plt.plot(history["val_loss"], label="Val Loss", color="coral", lw=2)
    plt.title("Évolution de la Perte (Loss)")
    plt.xlabel("Époque")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot([a * 100 for a in history["train_acc"]], label="Train Accuracy", color="royalblue", lw=2)
    plt.plot([a * 100 for a in history["val_acc"]], label="Val Accuracy", color="coral", lw=2)
    plt.title("Évolution de la Précision (Accuracy %)")
    plt.xlabel("Époque")
    plt.ylabel("Précision (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    curves_path = os.path.join(results_dir, "training_curves.png")
    plt.tight_layout()
    plt.savefig(curves_path, dpi=300)
    plt.close()
    print(f"Courbes d'entraînement enregistrées dans : {curves_path}")
    
    return model, test_acc, cm, test_preds, test_labels

if __name__ == "__main__":
    train_thermal_cnn()
