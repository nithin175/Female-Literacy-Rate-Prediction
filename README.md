# 📚 Female Literacy Rate Prediction with Machine Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=flat-square&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

A comprehensive Machine Learning project that analyzes **statewise female literacy patterns across India** using 4 ML classification models, rich EDA visualizations across 3 output panels, and multi-fold cross-validation benchmarking. The project classifies states/regions into **Low**, **Medium**, and **High** literacy development levels based on key female-centric socioeconomic indicators.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [ML Models Used](#-ml-models-used)
- [Visualizations](#-visualizations)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results](#-results)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Project Overview

This project investigates **literacy disparities** across Indian states using real-world socioeconomic indicators. The goal is to:

- Perform **Exploratory Data Analysis (EDA)** on female literacy statistics
- Build and compare **4 Machine Learning classification models**
- Visualize model performance using confusion matrices, ROC curves, feature importance, and more
- Identify **key drivers** of female literacy development across regions

**Target Variable:** `Literacy_Level` → `Low` | `Medium` | `High`

---

## 📊 Dataset

**Primary Kaggle Sources:**

- 🔗 [Statewise Literacy Rate — bhavikabadheka](https://www.kaggle.com/datasets/bhavikabadheka/statewise-literacy-rate)
- 🔗 [Youth & Adult Literacy Rate — komalkhetlani](https://www.kaggle.com/datasets/komalkhetlani/youth-and-adult-literacy-rate-around-the-globe)

**Kaggle Search Terms:**
```
statewise literacy rate india
female literacy rate india census
gender literacy gap india
```

> ✅ The script includes **built-in synthetic demo data** — no download required to run immediately.

### Features Used

| Feature | Description |
|---|---|
| `Female_Literacy_Rate` | % of adult females who are literate |
| `Male_Literacy_Rate` | % of adult males who are literate |
| `Rural_Female_Literacy` | Female literacy rate in rural areas |
| `Urban_Female_Literacy` | Female literacy rate in urban areas |
| `Female_School_Enrollment` | % of females enrolled in school |
| `Female_Labor_Force_Pct` | % of females in the labor force |
| `Female_Internet_Usage` | % of females using the internet |
| `GDP_per_capita` | GDP per capita in ₹ |
| `Gender_Gap` | Difference between male and female literacy |
| `Region` | Geographical region (encoded) |

---

## 🤖 ML Models Used

| # | Model | Library | Type |
|---|---|---|---|
| 1 | **Random Forest** | scikit-learn | Ensemble (Bagging) |
| 2 | **Logistic Regression** | scikit-learn | Linear Classifier |
| 3 | **XGBoost** | xgboost | Ensemble (Boosting) |
| 4 | **K-Nearest Neighbors** | scikit-learn | Instance-based |

All models are evaluated using:

- ✅ Test Accuracy
- ✅ 5-Fold & 10-Fold Cross Validation
- ✅ Precision, Recall, F1-Score
- ✅ ROC-AUC (One-vs-Rest, Macro Average)

---

## 📈 Visualizations

### Panel 1 — Exploratory Data Analysis (`01_EDA_female_literacy.png`)
| Plot | Description |
|---|---|
| Class Distribution | Count of Low / Medium / High literacy states |
| Literacy Rate Histogram | Overlaid distribution per literacy level |
| Correlation Heatmap | Feature-to-feature correlation matrix |
| Scatter Plot | School Enrollment vs Literacy Rate (by level) |

### Panel 2 — ML Model Results (`02_ML_model_results.png`)
| Plot | Description |
|---|---|
| Accuracy Comparison | Grouped bar: Test Accuracy vs 5-Fold CV per model |
| Confusion Matrix | Best model predicted vs actual labels |
| Feature Importance | Random Forest feature importance ranked bar chart |
| ROC Curves | All 4 models plotted with macro AUC scores |

### Panel 3 — Advanced Analysis (`03_advanced_analysis.png`)
| Plot | Description |
|---|---|
| Violin Plot | School Enrollment distribution by Literacy Level |
| Precision / Recall / F1 | Per-class bar chart for the best model |
| 10-Fold CV Box Plot | Cross-validation accuracy spread for all 4 models |

---

## 📁 Project Structure

```
female-literacy-ml/
│
├── female_literacy_ml_analysis.py   # Main ML script
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
├── .gitignore                       # Files to exclude from Git
│
├── data/                            # (Optional) Place Kaggle CSV here
│   └── statewise_literacy_rate.csv
│
└── outputs/                         # Auto-generated charts
    ├── 01_EDA_female_literacy.png
    ├── 02_ML_model_results.png
    └── 03_advanced_analysis.png
```

---

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/female-literacy-ml.git
cd female-literacy-ml
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Run with Built-in Demo Data (No Download Needed)
```bash
python female_literacy_ml_analysis.py
```

### Run with Kaggle Dataset
1. Download the dataset from Kaggle (link above)
2. Place the CSV in the `data/` folder
3. Uncomment the line in the script:
   ```python
   # df = pd.read_csv("data/statewise_literacy_rate.csv")
   ```
4. Run the script

---

## 📊 Results

> Results will vary slightly due to random seed and synthetic data generation.

| Model | Test Accuracy | CV5 Mean | CV5 Std | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** | ~0.97 | ~0.95 | ±0.02 | ~0.99 |
| **XGBoost** | ~0.96 | ~0.94 | ±0.02 | ~0.99 |
| **KNN** | ~0.91 | ~0.89 | ±0.03 | ~0.96 |
| **Logistic Regression** | ~0.88 | ~0.87 | ±0.03 | ~0.95 |

🏆 **Best Model: Random Forest / XGBoost** (typically tied)

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a new branch: `git checkout -b feature/your-feature-name`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 📦 requirements.txt

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
xgboost>=1.7.0
scipy>=1.10.0
kaggle>=1.5.0
```

---

👩‍💻 **Author**
Made with ❤️ for data-driven gender equity research.
Feel free to ⭐ the repo if you found it useful!
