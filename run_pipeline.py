"""
Projet 19 : Efficacité Énergétique des Centres de Données
Pipeline d'exécution complète (Génération de données -> Entraînement CNN -> Évaluation & Visualisation -> Démonstration HVAC).
"""

import os
import sys
import tempfile
import numpy as np

# Configurer un répertoire de cache accessible pour Matplotlib pour éviter les avertissements sous Windows
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))

# Ajouter le répertoire courant au PYTHONPATH
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

def run():
    print("=" * 70)
    print("   PROJET 19 : EFFICACITÉ ÉNERGÉTIQUE DES DATACENTERS")
    print("   MODÈLE CNN 2D - ANALYSE THERMIQUE & PILOTAGE REFROIDISSEMENT")
    print("=" * 70)
    
    # 1. Génération / Chargement des données
    data_file = os.path.join(CURRENT_DIR, "data", "datacenter_thermal_maps.npz")
    if not os.path.exists(data_file):
        print("\n[Étape 1/4] Génération des cartes thermiques et capteurs 2D...")
        from generate_dataset import save_dataset
        save_dataset(os.path.join(CURRENT_DIR, "data"))
    else:
        print(f"\n[Étape 1/4] Dataset trouvé : {data_file}")
        
    # 2. Entraînement du CNN
    print("\n[Étape 2/4] Entraînement du CNN avec optimisation AdamW & Scheduler...")
    from train_cnn import train_thermal_cnn
    model, test_acc, cm, test_preds, test_labels = train_thermal_cnn(
        data_path=data_file,
        epochs=20,
        batch_size=32,
        output_dir=os.path.join(CURRENT_DIR, "models"),
        results_dir=os.path.join(CURRENT_DIR, "results")
    )
    
    # 3. Visualisations & Évaluation
    print("\n[Étape 3/4] Génération des graphiques et de la matrice de confusion...")
    from evaluate_visualize import plot_confusion_matrix, plot_sample_thermal_predictions
    plot_confusion_matrix(cm, output_path=os.path.join(CURRENT_DIR, "results", "confusion_matrix.png"))
    plot_sample_thermal_predictions(
        model_path=os.path.join(CURRENT_DIR, "models", "best_thermal_cnn.pth"),
        data_path=data_file,
        output_path=os.path.join(CURRENT_DIR, "results", "sample_thermal_predictions.png")
    )
    
    # 4. Démonstration de l'intégration avec le contrôle HVAC
    print("\n[Étape 4/4] Démonstration du pilotage HVAC en temps réel...")
    from hvac_integration import DatacenterThermalAnalyzer
    analyzer = DatacenterThermalAnalyzer(os.path.join(CURRENT_DIR, "models", "best_thermal_cnn.pth"))
    
    # Simulation d'un relevé thermique en temps réel avec un point chaud à la baie (10, 8)
    simulated_temp = np.random.uniform(22.0, 24.5, (16, 16))
    simulated_temp[9:12, 7:10] += 7.5 # Hotspot localisé
    simulated_hum = np.random.uniform(40.0, 50.0, (16, 16))
    
    decision = analyzer.analyze_bay_thermal_map(simulated_temp, simulated_hum)
    rec = decision['hvac_recommendation']
    print("\n--- RÉSULTAT DU CONTRÔLEUR ÉNERGÉTIQUE HVAC ---")
    print(f"Statut Détecté        : {decision['class_name']} (Confiance: {decision['confidence']*100:.2f}%)")
    print(f"Température Maximale : {decision['max_rack_temperature_c']:.1f}°C")
    print(f"Régime Ventilateurs   : {rec['vitesse_ventilateurs_ratio']*100:.0f}%")
    print(f"Action Opérationnelle : {rec['statut']}")
    print(f"Explication Physique  : {rec['explication_physique']}")
    print(f"Consommation HVAC     : {rec['consommation_hvac_kw']} kW (PUE dynamique: {rec['pue_dynamique']})")
    print(f"Énergie Économisée    : {rec['energie_economisee_kwh_jour']} kWh/jour")
    print(f"Réduction CO2 Estimée : {rec['reduction_co2_kg_jour']} kg CO2/jour")
    print("=" * 70)
    print("Tous les livrables (modèle, graphiques, métriques) ont été générés avec succès !")

if __name__ == "__main__":
    run()
