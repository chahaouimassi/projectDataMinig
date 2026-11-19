"""
Projet 19 : Efficacité Énergétique des Centres de Données (Datacenters)
Générateur de données thermiques et d'humidité 2D des baies de serveurs.
Simule les cartes thermiques spatiales (Hot Aisle / Cold Aisle) avec diffusion thermique
et charge serveur conforme aux normes ASHRAE TC 9.9.
"""

import os
import numpy as np
import pandas as pd

def generate_datacenter_thermal_maps(
    num_samples: int = 3000,
    grid_size: tuple = (16, 16),
    random_seed: int = 42
):
    """
    Génère un ensemble d'échantillons de cartes thermiques 2D (Température + Humidité)
    et les étiquettes de criticité thermique associées.
    
    Canaux :
      - Canal 0 : Carte des températures (°C)
      - Canal 1 : Carte de l'humidité relative (% RH)
    
    Classes :
      - 0 : Optimal / Froid (< 22°C, opportunité d'économies d'énergie)
      - 1 : Normal / ASHRAE Recommandé (22°C - 27°C)
      - 2 : Alerte Point Chaud (27°C - 32°C, gradient thermique localisé)
      - 3 : Surchauffe Critique (> 32°C, risque panne matériel)
    """
    np.random.seed(random_seed)
    H, W = grid_size
    
    maps = np.zeros((num_samples, 2, H, W), dtype=np.float32)
    labels = np.zeros(num_samples, dtype=np.int64)
    metadata = []
    
    samples_per_class = num_samples // 4
    
    for i in range(num_samples):
        target_class = min(i // samples_per_class, 3)
        
        # Grille de base avec variations ambiantes
        if target_class == 0:
            # Sur-refroidi (Optimal / Froid) : 17 - 21.5°C
            base_temp = np.random.uniform(17.0, 20.0)
            noise_temp = np.random.normal(0, 0.4, (H, W))
            temp_map = base_temp + noise_temp
            # Humidité relative plus élevée quand la température est basse (50 - 65%)
            humidity_map = np.random.uniform(52.0, 65.0) + np.random.normal(0, 1.0, (H, W))
            
        elif target_class == 1:
            # Nominal (ASHRAE Recommandé) : 22 - 26.5°C
            base_temp = np.random.uniform(22.0, 25.0)
            noise_temp = np.random.normal(0, 0.6, (H, W))
            temp_map = base_temp + noise_temp
            # Gradient standard d'allée chaude / froide
            cold_aisle_effect = np.linspace(-1.0, 1.2, W)
            temp_map += cold_aisle_effect
            humidity_map = np.random.uniform(40.0, 50.0) + np.random.normal(0, 1.2, (H, W))
            
        elif target_class == 2:
            # Alerte Point Chaud (27 - 31.5°C) : Présence d'un point chaud localisé
            base_temp = np.random.uniform(23.0, 26.0)
            temp_map = base_temp + np.random.normal(0, 0.5, (H, W))
            # Ajout d'un point chaud gaussien (serveurs en charge intensive)
            num_hotspots = np.random.randint(1, 3)
            for _ in range(num_hotspots):
                center_y = np.random.randint(2, H - 2)
                center_x = np.random.randint(2, W - 2)
                intensity = np.random.uniform(4.5, 7.5)
                sigma = np.random.uniform(1.2, 2.5)
                
                y_idx, x_idx = np.ogrid[:H, :W]
                dist_sq = (y_idx - center_y)**2 + (x_idx - center_x)**2
                gaussian_patch = intensity * np.exp(-dist_sq / (2.0 * sigma**2))
                temp_map += gaussian_patch
                
            humidity_map = np.random.uniform(35.0, 45.0) - (temp_map - 23.0) * 0.8
            
        else: # target_class == 3
            # Surchauffe Critique (> 32°C) : Panne partielle de climatisation ou charge extrême
            base_temp = np.random.uniform(28.0, 31.0)
            temp_map = base_temp + np.random.normal(0, 0.7, (H, W))
            # Panache thermique étendu
            center_y = np.random.randint(3, H - 3)
            center_x = np.random.randint(3, W - 3)
            intensity = np.random.uniform(8.0, 14.0)
            sigma = np.random.uniform(2.5, 4.5)
            
            y_idx, x_idx = np.ogrid[:H, :W]
            dist_sq = (y_idx - center_y)**2 + (x_idx - center_x)**2
            gaussian_patch = intensity * np.exp(-dist_sq / (2.0 * sigma**2))
            temp_map += gaussian_patch
            
            # L'humidité chute drastiquement près des zones de surchauffe
            humidity_map = np.random.uniform(25.0, 35.0) - (temp_map - 28.0) * 0.6
            humidity_map = np.clip(humidity_map, 15.0, 75.0)

        # Assurer les bornes physiques
        temp_map = np.clip(temp_map, 15.0, 48.0)
        humidity_map = np.clip(humidity_map, 15.0, 80.0)
        
        maps[i, 0] = temp_map
        maps[i, 1] = humidity_map
        labels[i] = target_class
        
        metadata.append({
            "sample_id": i,
            "target_class": target_class,
            "max_temp": float(temp_map.max()),
            "mean_temp": float(temp_map.mean()),
            "min_humidity": float(humidity_map.min()),
            "mean_humidity": float(humidity_map.mean())
        })
        
    return maps, labels, pd.DataFrame(metadata)

def save_dataset(output_dir: str = None):
    """Génère et sauvegarde le dataset sur disque."""
    if output_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(base_dir, "data")
    os.makedirs(output_dir, exist_ok=True)
    print("Génération du dataset thermique du Datacenter (3000 échantillons 16x16)...")
    maps, labels, meta_df = generate_datacenter_thermal_maps(num_samples=3000, grid_size=(16, 16))
    
    npz_path = os.path.join(output_dir, "datacenter_thermal_maps.npz")
    np.savez_compressed(npz_path, maps=maps, labels=labels)
    
    csv_path = os.path.join(output_dir, "thermal_metadata.csv")
    meta_df.to_csv(csv_path, index=False)
    
    print(f"Dataset sauvegardé avec succès :")
    print(f" - Cartes 2D (.npz) : {npz_path} (Shape: {maps.shape})")
    print(f" - Métadonnées (.csv) : {csv_path} ({len(meta_df)} lignes)")
    return npz_path, csv_path

if __name__ == "__main__":
    save_dataset()
