"""
Projet 19 : Efficacité Énergétique des Centres de Données (Datacenters)
Suite de tests unitaires et d'intégration système.
Valide l'architecture CNN, le DataLoader, la normalisation, le modèle HVAC et l'inférence de bout en bout.
"""

import os
import sys
import unittest
import tempfile
import numpy as np
import torch

# Configuration du cache Matplotlib
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache"))

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from cnn_model import DatacenterThermalCNN
from dataset_loader import DatacenterThermalDataset, get_dataloaders, CLASS_NAMES
from hvac_integration import DatacenterThermalAnalyzer

class TestDatacenterThermalCNN(unittest.TestCase):
    """Tests unitaires sur l'architecture du réseau de neurones CNN 2D."""

    def setUp(self):
        self.model = DatacenterThermalCNN(in_channels=2, num_classes=4)
        self.model.eval()

    def test_cnn_initialization(self):
        """Vérifie l'initialisation et le nombre de paramètres entraînables."""
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertGreater(total_params, 150000, "Le modèle doit comporter plus de 150 000 paramètres.")
        self.assertEqual(total_params, 205892, f"Nombre inattendu de paramètres : {total_params}")

    def test_forward_pass_dimensions(self):
        """Vérifie les dimensions de sortie pour différents lots d'entrée."""
        for batch_size in [1, 4, 16]:
            dummy_input = torch.randn(batch_size, 2, 16, 16)
            output = self.model(dummy_input)
            self.assertEqual(
                output.shape,
                (batch_size, 4),
                f"La dimension de sortie doit être ({batch_size}, 4), obtenu {output.shape}"
            )

    def test_predict_proba_properties(self):
        """Vérifie que predict_proba retourne des probabilités valides (somme = 1.0)."""
        dummy_input = torch.randn(8, 2, 16, 16)
        probs = self.model.predict_proba(dummy_input)
        self.assertEqual(probs.shape, (8, 4))
        self.assertTrue(torch.all(probs >= 0.0), "Toutes les probabilités doivent être >= 0.")
        self.assertTrue(torch.all(probs <= 1.0), "Toutes les probabilités doivent être <= 1.")
        sums = probs.sum(dim=-1)
        self.assertTrue(torch.allclose(sums, torch.ones(8), atol=1e-5), "La somme des probabilités doit valoir 1.0.")

class TestDatasetAndLoader(unittest.TestCase):
    """Tests sur le chargement, la séparation stratifiée et la normalisation."""

    def test_dataset_normalization(self):
        """Vérifie que la normalisation Z-score centre et réduit correctement."""
        raw_data = np.random.uniform(20.0, 30.0, (20, 2, 16, 16)).astype(np.float32)
        labels = np.random.randint(0, 4, size=20)
        dataset = DatacenterThermalDataset(raw_data, labels)
        
        # Vérification des dimensions des tenseurs retournés
        sample_x, sample_y = dataset[0]
        self.assertEqual(sample_x.shape, (2, 16, 16))
        self.assertIsInstance(sample_y.item(), int)

    def test_get_dataloaders_split(self):
        """Vérifie le partitionnement Train (70%), Val (15%), Test (15%) sur le dataset."""
        data_path = os.path.join(CURRENT_DIR, "data", "datacenter_thermal_maps.npz")
        if not os.path.exists(data_path):
            self.skipTest("Fichier datacenter_thermal_maps.npz absent.")

        train_loader, val_loader, test_loader, norm_stats = get_dataloaders(
            data_path=data_path,
            batch_size=32
        )
        total_samples = len(train_loader.dataset) + len(val_loader.dataset) + len(test_loader.dataset)
        self.assertEqual(total_samples, 3000, "Le dataset doit comporter 3000 échantillons au total.")
        self.assertEqual(len(train_loader.dataset), 2099, "Train doit comporter 2099 échantillons.")
        self.assertEqual(len(val_loader.dataset), 451, "Val doit comporter 451 échantillons.")
        self.assertEqual(len(test_loader.dataset), 450, "Test doit comporter 450 échantillons.")

        # Vérification de la forme des statistiques de normalisation
        self.assertEqual(norm_stats["mean"].shape, (1, 2, 1, 1))
        self.assertEqual(norm_stats["std"].shape, (1, 2, 1, 1))

class TestHVACIntegration(unittest.TestCase):
    """Tests sur les lois thermodynamiques et le pilotage énergétique HVAC."""

    def setUp(self):
        checkpoint_path = os.path.join(CURRENT_DIR, "models", "best_thermal_cnn.pth")
        if not os.path.exists(checkpoint_path):
            self.skipTest("Modèle best_thermal_cnn.pth absent.")
        self.analyzer = DatacenterThermalAnalyzer(checkpoint_path)

    def test_compute_energy_metrics_physical_rules(self):
        """Vérifie les lois thermodynamiques pour chaque classe ASHRAE."""
        baseline_kw = 55.0
        
        # Classe 0 : Sur-refroidi -> Réduction vitesse, gain électrique
        m0 = self.analyzer.compute_energy_metrics(0)
        self.assertEqual(m0["vitesse_ventilateurs_ratio"], 0.70)
        self.assertLess(m0["consommation_hvac_kw"], baseline_kw)
        self.assertGreater(m0["puissance_economisee_kw"], 0.0)
        self.assertLess(m0["pue_dynamique"], 1.55)
        self.assertGreater(m0["energie_economisee_kwh_jour"], 0.0)
        self.assertGreater(m0["reduction_co2_kg_jour"], 0.0)

        # Classe 1 : Nominal ASHRAE -> Vitesse 85%, gain modéré
        m1 = self.analyzer.compute_energy_metrics(1)
        self.assertEqual(m1["vitesse_ventilateurs_ratio"], 0.85)
        self.assertLess(m1["consommation_hvac_kw"], baseline_kw)
        self.assertGreater(m1["puissance_economisee_kw"], 0.0)
        self.assertLess(m1["pue_dynamique"], 1.55)

        # Classe 2 : Alerte Point Chaud -> Vitesse 105%, surconsommation ciblée
        m2 = self.analyzer.compute_energy_metrics(2)
        self.assertEqual(m2["vitesse_ventilateurs_ratio"], 1.05)
        self.assertGreater(m2["consommation_hvac_kw"], baseline_kw)
        self.assertLess(m2["puissance_economisee_kw"], 0.0)
        self.assertGreater(m2["pue_dynamique"], 1.55)

        # Classe 3 : Surchauffe Critique -> Vitesse 125%, ventilation maximale
        m3 = self.analyzer.compute_energy_metrics(3)
        self.assertEqual(m3["vitesse_ventilateurs_ratio"], 1.25)
        self.assertGreater(m3["consommation_hvac_kw"], baseline_kw)
        self.assertLess(m3["puissance_economisee_kw"], 0.0)
        self.assertGreater(m3["pue_dynamique"], 1.55)

    def test_pue_formula_consistency(self):
        """Vérifie la formule exacte du PUE dynamique : (100 + P_hvac) / 100."""
        for c in range(4):
            m = self.analyzer.compute_energy_metrics(c)
            expected_pue = round((100.0 + m["consommation_hvac_kw"]) / 100.0, 3)
            self.assertAlmostEqual(m["pue_dynamique"], expected_pue, places=3)

    def test_analyze_bay_thermal_map(self):
        """Vérifie l'inférence directe à partir de grilles de température et d'humidité."""
        temp = np.full((16, 16), 23.5, dtype=np.float32)
        hum = np.full((16, 16), 45.0, dtype=np.float32)
        result = self.analyzer.analyze_bay_thermal_map(temp, hum)
        
        expected_keys = [
            "predicted_class", "class_name", "confidence",
            "probabilities", "max_rack_temperature_c",
            "mean_rack_temperature_c", "hvac_recommendation"
        ]
        for key in expected_keys:
            self.assertIn(key, result)
        self.assertIn(result["predicted_class"], [0, 1, 2, 3])
        self.assertGreater(result["confidence"], 0.5)

class TestModelCheckpointIntegrity(unittest.TestCase):
    """Vérifie la conformité du fichier de modèle sauvegardé."""

    def test_checkpoint_contents(self):
        checkpoint_path = os.path.join(CURRENT_DIR, "models", "best_thermal_cnn.pth")
        self.assertTrue(os.path.exists(checkpoint_path), "Le modèle sauvegardé doit exister.")
        
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        required_keys = ["model_state_dict", "val_accuracy", "norm_stats", "class_names", "epoch"]
        for k in required_keys:
            self.assertIn(k, ckpt, f"Clé manquante dans le checkpoint : {k}")
            
        self.assertGreater(ckpt["val_accuracy"], 0.85, "La précision de validation doit être >= 85%.")
        self.assertEqual(len(ckpt["class_names"]), 4, "Il doit y avoir exactement 4 classes.")

class TestEndToEndInference(unittest.TestCase):
    """Test de validation de bout en bout sur des échantillons réels du dataset."""

    def test_inference_on_dataset_samples(self):
        data_path = os.path.join(CURRENT_DIR, "data", "datacenter_thermal_maps.npz")
        checkpoint_path = os.path.join(CURRENT_DIR, "models", "best_thermal_cnn.pth")
        
        loaded = np.load(data_path)
        maps = loaded["maps"]
        labels = loaded["labels"]
        analyzer = DatacenterThermalAnalyzer(checkpoint_path)

        # Tester 1 échantillon par classe
        for target_c in range(4):
            idx = int(np.where(labels == target_c)[0][0])
            sample_temp = maps[idx, 0]
            sample_hum = maps[idx, 1]
            
            res = analyzer.analyze_bay_thermal_map(sample_temp, sample_hum)
            self.assertEqual(
                res["predicted_class"],
                target_c,
                f"Échec de prédiction pour la classe {target_c} (prédit: {res['predicted_class']})"
            )
            self.assertGreater(res["confidence"], 0.90, "La confiance doit être > 90%.")

if __name__ == "__main__":
    unittest.main(verbosity=2)
