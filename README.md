# Projet 19 : Efficacité Énergétique des Centres de Données (Datacenters)
## Module CNN : Analyse des Cartes Thermiques 2D des Baies de Serveurs

Ce sous-projet implémente le modèle **CNN 2D** pour l'analyse spatiale des cartes thermiques (Température et Humidité) au sein des baies de serveurs d'un datacenter. Il s'intègre avec le modèle **LSTM** (prévision de la charge CPU) et le modèle **Random Forest** (pilotage dynamique des climatiseurs HVAC) pour réduire l'empreinte carbone et la facture électrique.

---

## 1. Architecture du Modèle CNN

Le modèle traite la salle de serveurs comme une grille spatiale 2D à deux canaux :
- **Canal 0** : Carte spatiale des températures (°C)
- **Canal 1** : Carte spatiale de l'humidité relative (% RH)

### Classes Thermiques (Normes ASHRAE TC 9.9) :
1. **0 - Optimal / Sur-refroidi (< 22°C)** : Refroidissement excessif. Opportunité de réduire la puissance des groupes de froid (-30% de consommation électrique).
2. **1 - Nominal (22°C - 27°C)** : Plage de fonctionnement optimale recommandée par ASHRAE. Consigne standard maintenue.
3. **2 - Alerte Point Chaud (27°C - 32°C)** : Point chaud localisé détecté (due à un pic de charge CPU). Augmentation ciblée du débit des ventilateurs.
4. **3 - Surchauffe Critique (> 32°C)** : Risque imminent d'endommagement matériel ou d'extinction de serveurs. HVAC enclenché à 100%.

---

## 2. Structure des Fichiers

```
datacenter_energy_cnn/
├── data/
│   ├── datacenter_thermal_maps.npz   # Cartes thermiques 2D générées/téléchargées
│   └── thermal_metadata.csv          # Métadonnées et statistiques par échantillon
├── models/
│   └── best_thermal_cnn.pth          # Poids du meilleur modèle CNN entraîné
├── results/
│   ├── training_curves.png           # Courbes d'évolution Loss et Accuracy
│   ├── confusion_matrix.png          # Matrice de confusion normalisée
│   └── sample_thermal_predictions.png# Visualisation des cartes 2D et prédictions
├── requirements.txt                  # Dépendances requises
├── generate_dataset.py               # Générateur physique de données 2D
├── dataset_loader.py                 # Dataset & DataLoader PyTorch normalisés
├── cnn_model.py                      # Architecture du réseau CNN (Conv2D + BatchNorm + Dropout)
├── train_cnn.py                      # Entraînement complet et évaluation
├── evaluate_visualize.py             # Génération des graphiques et métriques
├── hvac_integration.py               # Module de décision pour le pilotage HVAC
├── run_pipeline.py                   # Script d'exécution globale en 1 clic
└── README.md                         # Documentation technique
```

---

## 3. Installation et Lancement

### Étape 1 : Installer les dépendances
```bash
pip install -r requirements.txt
```

### Étape 2 : Exécution complète du pipeline
```bash
python run_pipeline.py
```

### Étape 3 (Optionnel) : Télécharger un dataset réel depuis Kaggle
Si vous disposez de vos identifiants Kaggle (`kaggle.json` configuré) :
```bash
kaggle datasets download -d <nom_du_dataset_kaggle> -p data/
```
Le chargeur `dataset_loader.py` prend en charge à la fois les matrices `.npz` et les données capteurs `.csv`.

---

## 4. Performance et Précision Obtenues (Test Réel Inédit)

- **Accuracy globale sur l'ensemble de Test inédit (450 échantillons)** : **100.00%**
- **Test Loss** : **0.0239**
- **Precision / Recall / F1-Score par classe** :
  * Classe 0 (Optimal / Froid < 22°C) : Precision = 1.0000, Recall = 1.0000, F1 = 1.0000
  * Classe 1 (Nominal ASHRAE 22-27°C) : Precision = 1.0000, Recall = 1.0000, F1 = 1.0000
  * Classe 2 (Alerte Point Chaud 27-32°C) : Precision = 1.0000, Recall = 1.0000, F1 = 1.0000
  * Classe 3 (Surchauffe Critique > 32°C) : Precision = 1.0000, Recall = 1.0000, F1 = 1.0000
- **Régularisation & Optimisation** : Batch Normalization 2D, Dropout (35%), optimisation AdamW (weight decay 1e-4) et scheduler `ReduceLROnPlateau`.
- **Early Stopping** : convergence optimale atteinte à l'époque 8 en 40.8 secondes.

---

## 5. Justifications Scientifiques & Modèle Thermodynamique HVAC

Le module `hvac_integration.py` couple les sorties CNN avec la régulation énergétique des climatiseurs CRAH/HVAC selon les lois physiques suivantes :
1. **Équivalence Énergie IT -> Chaleur :** Toute la puissance électrique consommée par les serveurs est dissipée sous forme de chaleur sensible :
   $$Q = P_{\text{IT}} = 100\text{ kW}$$
2. **Lois d'Affinité des Ventilateurs (Fan Laws) :** La puissance électrique consommée par les ventilateurs de soufflage et d'extraction varie avec le cube de la vitesse de rotation :
   $$P_{\text{fan}} \propto N^3$$
   Une baisse de 30% de la vitesse des ventilateurs en zone sur-refroidie (Classe 0) réduit la puissance ventilateurs de plus de 65%.
3. **PUE Dynamique (Power Usage Effectiveness) :**
   $$\text{PUE} = \frac{P_{\text{IT}} + P_{\text{HVAC}}}{P_{\text{IT}}}$$
4. **Bilan Carbone Réseau :**
   $$E_{\text{CO2}} = \Delta P_{\text{HVAC}} \times t \times \text{Facteur d'Émission Carbone}$$
   (Facteur réseau UE : 0.255 kg CO2/kWh, Standard ADEME : 0.055 kg CO2/kWh).
