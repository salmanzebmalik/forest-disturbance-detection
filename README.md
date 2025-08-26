````markdown
# Forest Disturbance Detection using Machine Learning

Detecting forest disturbances (e.g., deforestation, drought, storm damage, insect attacks) from **satellite spectral data** using supervised learning methods.  
This project was developed as part of the **Machine Learning & Data Engineering course at the University of Münster**.

---

## 🌍 Problem Statement
A forest disturbance is any natural or human-caused event that disrupts forest structure and ecosystem functions.  
The task: **binary classification** of pixels over time to detect disturbances (`0 = no disturbance`, `1 = disturbance`, `-1 = no prediction`).

We focus on time-series satellite data and design an ML model that generalizes well under **extreme class imbalance** (99% "no disturbance").

---

## 📊 Dataset & Features
- **Raw Input**: ~15,000 labeled pixels with ~30 time steps each.  
- **Core Spectral Bands**: RED, NIR, BLUE, GREEN, SWIR1, SWIR2.  
- **Engineered Indices**:
  - NDVI (Normalized Difference Vegetation Index)  
  - NBR (Normalized Burn Ratio)  
  - EVI (Enhanced Vegetation Index)  
  - Tasseled Cap Transformations (TCB, TCG, TCW).  
- **Temporal Features**: Year-over-year deltas of spectral/vegetation indices.  
- **Drop Flags**: Z-score anomaly flags to capture sudden vegetation loss.

---

## 🧠 Model
- **ExtraTreesClassifier** used for interpretability of feature importances.  
- **XGBoost Classifier** chosen as final model due to:
  - Robustness on tabular time-series data.  
  - Ability to handle missing values.  
  - Strong performance under class imbalance.  

**Hyperparameter Tuning**:  
- Used **Optuna** with `GroupKFold` CV (grouped by `numerical_id` to avoid spatial leakage).  
- Optimized decision threshold on hold-out validation set (`threshold = 0.67`).  
- Tested imbalance strategies: `scale_pos_weight` (best), SMOTE oversampling, and custom loss functions.

---

## 📈 Results
- **F1-score**: **0.918** (preferred over accuracy due to imbalance).  
- **Confusion Matrix**:  
  - True Negatives: 87,669  
  - True Positives: 328  
  - False Negatives: 39  
  - False Positives: 19  
- **ROC-AUC**: ~1.00 (near-perfect separability).  
- **t-SNE visualization** shows misclassifications cluster in specific feature regions.  

---

## 📂 Repository Structure
```bash
project-name/
│
├── README.md                <- Project overview (this file)
├── requirements.txt          <- Python dependencies
├── environment.yml           <- Conda environment spec (optional)
├── .gitignore                <- Ignore datasets, models, logs
│
├── data/
│   ├── raw/                  <- Original dataset.json & user_relations.csv
│   ├── processed/            <- Cleaned datasets
│   └── external/             <- Benchmark datasets (if any)
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── models/                   <- Trained models (excluded from GitHub)
│
├── results/
│   ├── figures/              <- Cluster diagrams, embeddings, network graphs
│   └── metrics.json          <- Scores from evaluation metrics
│
├── app/                      <- Streamlit/Docker deployment (optional)
│   ├── streamlit_app.py
│   ├── dockerfile
│   └── requirements.txt
│
└── tests/                    <- Unit tests
    ├── test_preprocessing.py
    ├── test_train.py
    └── test_evaluate.py
````

---

## ⚙️ Installation

```bash
# Clone repository
git clone https://github.com/your-username/project-name.git
cd project-name

# Option 1: Using pip
pip install -r requirements.txt

# Option 2: Using conda
conda env create -f environment.yml
conda activate forest-ml
```

---

## 🚀 Usage

1. **Preprocess Data**

   ```bash
   python src/preprocessing.py
   ```
2. **Train Model**

   ```bash
   python src/train.py
   ```
3. **Evaluate Model**

   ```bash
   python src/evaluate.py
   ```
4. **Run Streamlit App (optional)**

   ```bash
   streamlit run app/streamlit_app.py
   ```

---

## ✅ Evaluation Metric

We use **F1-score** instead of accuracy:

* Accuracy is misleading with severe class imbalance (>99% negative class).
* F1-score balances **precision** (avoiding false alarms) and **recall** (catching disturbances).

---

## 🔮 Future Work

* Hard example mining for rare disturbance cases.
* Semi-supervised learning (pseudo-labeling, self-training).
* Advanced ensemble methods for improved robustness.

---

## 📜 License

This project is for **academic and educational purposes only** (University of Münster, 2025).
Contact for collaboration or reuse: \salmanzaibmalik@gmail.com

```
