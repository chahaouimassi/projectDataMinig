"""
Projet 19 : Efficacité Énergétique des Centres de Données
Module d'intégration : Connexion du CNN (Analyse Cartes Thermiques)
avec le pilote HVAC (Random Forest) et prévision de charge (LSTM).
"""

import os
import numpy as np
import torch
from cnn_model import DatacenterThermalCNN
from dataset_loader import CLASS_NAMES

class DatacenterThermalAnalyzer:
    """
    Interface d'inférence en temps réel pour le CNN et couplage HVAC.
    Prend en entrée une carte thermique 2D brute (H, W, 2)
    et produit le vecteur d'état thermique pour le contrôleur HVAC avec
    justifications physiques et thermodynamiques conformes aux normes ASHRAE TC 9.9.

    Hypothèses scientifiques de modélisation :
      - Charge IT nominale de la baie : 100 kW (100% converti en chaleur sensible : Q = P_IT)
      - PUE de référence : 1.55 (Consommation HVAC de référence : 55 kW)
      - Lois d'affinité des ventilateurs (Fan Affinity Laws) : P_fan proportionnelle au cube de la vitesse (N^3)
      - Facteur d'émission carbone réseau :
          * Standard ADEME / France (mix décarboné) : 0.055 kg CO2 / kWh
          * Moyenne Européenne (mix UE-27) : 0.255 kg CO2 / kWh
    """
    def __init__(self, model_checkpoint_path: str = None, carbon_intensity: float = 0.255):
        if model_checkpoint_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_checkpoint_path = os.path.join(base_dir, "models", "best_thermal_cnn.pth")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_checkpoint_path, map_location=self.device, weights_only=False)
        
        self.model = DatacenterThermalCNN(in_channels=2, num_classes=4).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        
        self.mean = checkpoint["norm_stats"]["mean"]
        self.std = checkpoint["norm_stats"]["std"]
        self.class_names = checkpoint["class_names"]
        self.carbon_intensity = carbon_intensity  # kg CO2 / kWh

    def compute_energy_metrics(self, predicted_class: int, hours: float = 24.0) -> dict:
        """
        Calcule la puissance, les économies d'énergie et la réduction d'émissions de CO2
        selon les lois thermodynamiques du refroidissement de datacenter.
        """
        # Baseline HVAC : 55 kW en régime conventionnel statique (sur-refroidissement constant)
        baseline_hvac_kw = 55.0
        
        # Coefficients de régime HVAC selon la classe CNN
        regimes = {
            0: {
                "statut": "Sur-refroidi / Économie d'énergie maximale",
                "hvac_speed_ratio": 0.70, # Vitesse ventilateurs réduite à 70%
                "explication": "Température < 22°C. Risque nul. Réduction de la vitesse des ventilateurs (loi d'affinité P ~ N^3)."
            },
            1: {
                "statut": "Nominal / Recommandé ASHRAE TC 9.9",
                "hvac_speed_ratio": 0.85, # Vitesse optimale ASHRAE (22-27°C)
                "explication": "Zone thermique idéale. Climatisation régulée en boucle fermée sans sur-refroidissement."
            },
            2: {
                "statut": "Alerte Point Chaud Détecté",
                "hvac_speed_ratio": 1.05, # Débit d'air augmenté sur les baies critiques
                "explication": "Point chaud localisé (27-32°C). Accélération ciblée pour dissiper le pic de charge CPU."
            },
            3: {
                "statut": "Surchauffe Critique Immédiate",
                "hvac_speed_ratio": 1.25, # Refroidissement maximal d'urgence
                "explication": "Température > 32°C. Risque d'extinction matérielle. Climatiseurs CRAH à pleine puissance."
            }
        }
        
        cfg = regimes[predicted_class]
        ratio = cfg["hvac_speed_ratio"]
        
        # Modèle de consommation HVAC : fraction fixe (chiller/pompes ~ 60%) + fraction variable ventilateurs (40% * ratio^3)
        p_chiller = baseline_hvac_kw * 0.60 * (1.0 + 0.3 * (ratio - 1.0))
        p_fans = baseline_hvac_kw * 0.40 * (ratio ** 3)
        actual_hvac_kw = round(p_chiller + p_fans, 2)
        
        # Économie par rapport au baseline conventionnel (souvent sur-refroidi à fond = 55 kW)
        delta_kw = round(baseline_hvac_kw - actual_hvac_kw, 2)
        energy_saved_kwh_per_day = round(delta_kw * hours, 2)
        co2_saved_kg_per_day = round(energy_saved_kwh_per_day * self.carbon_intensity, 2)
        
        # PUE dynamique instantané (IT = 100 kW constant)
        it_power_kw = 100.0
        dynamic_pue = round((it_power_kw + actual_hvac_kw) / it_power_kw, 3)
        
        return {
            "statut": cfg["statut"],
            "explication_physique": cfg["explication"],
            "vitesse_ventilateurs_ratio": ratio,
            "consommation_hvac_kw": actual_hvac_kw,
            "puissance_economisee_kw": delta_kw,
            "energie_economisee_kwh_jour": energy_saved_kwh_per_day,
            "reduction_co2_kg_jour": co2_saved_kg_per_day,
            "pue_dynamique": dynamic_pue
        }

    def analyze_bay_thermal_map(self, temp_grid: np.ndarray, hum_grid: np.ndarray) -> dict:
        """
        Analyse une matrice 2D de capteurs de baie (ex: 16x16 baies / hauteurs U).
        """
        raw_tensor = np.stack([temp_grid, hum_grid], axis=0)[np.newaxis, ...]
        normalized = (raw_tensor - self.mean) / self.std
        x = torch.tensor(normalized, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            probs = self.model.predict_proba(x).cpu().numpy()[0]
            predicted_class = int(np.argmax(probs))
            confidence = float(probs[predicted_class])
            
        hvac_metrics = self.compute_energy_metrics(predicted_class)
        
        return {
            "predicted_class": predicted_class,
            "class_name": self.class_names[predicted_class],
            "confidence": confidence,
            "probabilities": {name: float(p) for name, p in zip(self.class_names, probs)},
            "max_rack_temperature_c": float(np.max(temp_grid)),
            "mean_rack_temperature_c": float(np.mean(temp_grid)),
            "hvac_recommendation": hvac_metrics
        }

def demonstrate_all_hvac_regimes(analyzer: DatacenterThermalAnalyzer = None):
    """
    Démonstration complète testant les 4 régimes thermiques ASHRAE
    et affichant l'impact énergétique et environnemental pour chaque scénario.
    """
    if analyzer is None:
        analyzer = DatacenterThermalAnalyzer()

    print("=" * 88)
    print("   TEST DES 4 RÉGIMES THERMIQUES ET PILOTAGE ÉNERGÉTIQUE HVAC (PROJET 19)")
    print("=" * 88)
    
    np.random.seed(42)
    # Définition de 4 scénarios représentatifs (16x16 baies)
    scenarios = [
        {
            "id": 0,
            "nom": "Régime 0 : Baie Sur-refroidie (Optimal / Temp < 22°C)",
            "temp": np.random.uniform(17.5, 20.0, (16, 16)),
            "hum": np.random.uniform(55.0, 62.0, (16, 16)),
        },
        {
            "id": 1,
            "nom": "Régime 1 : Fonctionnement Nominal ASHRAE (22°C - 27°C)",
            "temp": np.random.uniform(22.5, 25.0, (16, 16)),
            "hum": np.random.uniform(42.0, 48.0, (16, 16)),
        },
        {
            "id": 2,
            "nom": "Régime 2 : Alerte Point Chaud Localisé (27°C - 32°C)",
            "temp": np.random.uniform(23.0, 25.5, (16, 16)),
            "hum": np.random.uniform(38.0, 45.0, (16, 16)),
            "hotspot": (slice(6, 10), slice(6, 10), 6.0)
        },
        {
            "id": 3,
            "nom": "Régime 3 : Surchauffe Critique Immédiate (> 32°C)",
            "temp": np.random.uniform(28.0, 30.5, (16, 16)),
            "hum": np.random.uniform(25.0, 35.0, (16, 16)),
            "hotspot": (slice(4, 12), slice(4, 12), 10.5)
        }
    ]

    results = []
    for sc in scenarios:
        temp_grid = sc["temp"].copy()
        hum_grid = sc["hum"].copy()
        if "hotspot" in sc:
            y_s, x_s, delta = sc["hotspot"]
            temp_grid[y_s, x_s] += delta
            hum_grid[y_s, x_s] = np.clip(hum_grid[y_s, x_s] - delta * 0.7, 15.0, 80.0)

        decision = analyzer.analyze_bay_thermal_map(temp_grid, hum_grid)
        rec = decision["hvac_recommendation"]
        results.append((sc, decision, rec))

        print(f"\n--- {sc['nom']} ---")
        print(f"  • Classe Prédite       : {decision['class_name']} (Confiance : {decision['confidence']*100:.2f}%)")
        print(f"  • Températures Baie    : Max = {decision['max_rack_temperature_c']:.1f}°C | Moyenne = {decision['mean_rack_temperature_c']:.1f}°C")
        print(f"  • Statut Opérationnel  : {rec['statut']}")
        print(f"  • Vitesse Ventilateurs : {rec['vitesse_ventilateurs_ratio']*100:.0f}% du régime nominal")
        print(f"  • Puissance HVAC       : {rec['consommation_hvac_kw']} kW (vs Baseline 55.00 kW)")
        print(f"  • Puissance Économisée : {rec['puissance_economisee_kw']:+.2f} kW")
        print(f"  • PUE Dynamique        : {rec['pue_dynamique']:.3f} (Baseline = 1.550)")
        print(f"  • Économie d'Énergie   : {rec['energie_economisee_kwh_jour']:+.1f} kWh/jour")
        print(f"  • Émissions CO2 Évitées: {rec['reduction_co2_kg_jour']:+.1f} kg CO2/jour")
        print(f"  • Justification        : {rec['explication_physique']}")

    print("\n" + "=" * 88)
    print("   SYNTHÈSE COMPARATIVE DES 4 RÉGIMES THERMIQUES")
    print("=" * 88)
    print(f"{'Régime':<30} | {'Ventilateurs':<12} | {'P_HVAC (kW)':<11} | {'PUE':<6} | {'Gain kWh/j':<10} | {'CO2 évité/j'}")
    print("-" * 88)
    for sc, decision, rec in results:
        print(f"{decision['class_name']:<30} | {rec['vitesse_ventilateurs_ratio']*100:>10.0f}% | {rec['consommation_hvac_kw']:>11.2f} | {rec['pue_dynamique']:>6.3f} | {rec['energie_economisee_kwh_jour']:>+10.1f} | {rec['reduction_co2_kg_jour']:>+8.1f} kg")
    print("=" * 88)
    return results

if __name__ == "__main__":
    demonstrate_all_hvac_regimes()
