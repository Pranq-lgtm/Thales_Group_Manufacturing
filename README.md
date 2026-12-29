# ⚙️ AI-Based Manufacturing Efficiency Classification Dashboard

> Real-Time Classification, Target-Leakage Audit & Statistical Diagnostics Using Industrial IoT Sensor, Production Quality, and 6G Network Telemetry

An interactive Streamlit dashboard that classifies manufacturing efficiency states (**High**, **Medium**, **Low**) across a fleet of 50 industrial machines using 100,000 telemetry records — **and rigorously audits target leakage, validation methodology, feature importance concentration, and fleet/sensor homogeneity**.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🔍 Key Audit Findings (Post-Review Revision)

In response to evaluator feedback questioning near-100% accuracy, feature-importance concentration, fleet uniformity, and identical sensor averages, a full statistical and leakage audit was built directly into the dashboard:

1. **Deterministic Target Rule (Direct Leakage)**: `Efficiency_Status` is directly defined by only two raw inputs:
   - **High**: `Production_Speed_units_per_hr > 400` AND `Error_Rate_% < 2.0`
   - **Medium**: `Production_Speed_units_per_hr > 200` AND `Error_Rate_% < 5.0` *(excluding High)*
   - **Low**: All remaining records (`Speed ≤ 200` OR `Error Rate ≥ 5.0`)
   - This rule matches **99,994 / 100,000 (99.994%)** strictly and **99,998 / 100,000 (99.998%)** with inclusive boundaries (the remaining 2–6 records are CSV 3-decimal rounding artifacts at `2.000` / `5.000`).
2. **Indirect Proxy Leakage**: Dropping raw `Production_Speed_units_per_hr` and `Error_Rate_%` while keeping engineered ratios (`Error_to_Output_Ratio`, `Total_Fault_to_Output_Ratio`, `Energy_Efficiency_Ratio`) still yields **96.26% Macro F1 / 0.9990 ROC-AUC** (`HistGBDT`) because those ratios encode the rule variables.
3. **True Leak-Free Performance Collapses to Chance**: When both rule variables and derived ratios are excluded (`12` pure sensor, 6G, and mode features), **Macro OvR ROC-AUC ≈ 0.50** and **Balanced Accuracy ≈ 33.3%** — matching a zero-skill majority-class baseline (`77.83%` raw accuracy, `33.33%` balanced accuracy, `29.18%` Macro F1).
4. **Why Every Machine Is >75% Low & Sensor Averages Look Identical**:
   - Under independent uniform sampling of `Speed ~ U(50, 500)` and `Error ~ U(0, 15)`, theoretical class shares are **2.963% High**, **19.259% Medium**, and **77.778% Low** (observed: **2.986%**, **19.189%**, **77.825%**).
   - Chi-square tests confirm `Efficiency_Status` is independent of both **Machine ID** (`χ² = 89.79, dof = 98, p = 0.711`; per-machine spread matches binomial sampling variance) and **Operation Mode** (`χ² = 3.58, dof = 4, p = 0.465`).
   - All other raw numeric features (Temperature, Vibration, Power, 6G Latency, Packet Loss, QC Defect Rate, Predictive Maintenance Score) show **max |r| = 0.0075** pairwise correlation and non-significant ANOVA/KS uniformity p-values across classes.

---

## 🧩 Dashboard Modules (5 Tabs)

| # | Module | Description |
|---|--------|-------------|
| 1 | **Prediction & Benchmark** | Live inference simulator with deterministic 2-feature rule check, Leakage-Status banner, independent 20% holdout benchmark table (with **Majority-Class Dummy** baseline), 5-fold CV results, toggleable raw/normalized confusion matrix, and per-class Precision/Recall/F1 report. |
| 2 | **Machine-Level Insights** | Stacked efficiency bars, **Low-Efficiency % control chart with 95% binomial expectation band**, Chi-square homogeneity metrics, individual machine daily trajectory, sampling-variation caveat on the Top-10 ranking, and per-machine raw-sensor ANOVA table. |
| 3 | **Explainability (XAI)** | Side-by-side **Model-Native Importance** and **Held-Out Permutation Importance (Δ Macro F1)** color-coded by leakage role, plus **model-faithful local attributions** (exact standardized log-odds for Logistic Regression; marginal baseline-occlusion ΔP for tree models). |
| 4 | **Sensor & 6G Diagnostics** | Operation Mode breakdown with Chi-square test, annotated Speed vs. Error phase-space boundaries, interactive class distribution boxplots, **raw feature Pearson correlation heatmap**, and full **ANOVA / Kruskal-Wallis / η² / KS Uniformity** hypothesis testing table. |
| 5 | **Data Audit & Validation** | Dataset quality metrics, exact rule reconstruction table with expandable boundary-rounding mismatch rows, complete train/CV/test methodology documentation, **3-regime leakage ablation study**, and **chronological + unseen-machine generalization checks**. |

---

## 🛠 Tech Stack

| Component | Library |
|-----------|---------|
| Web framework | [Streamlit](https://streamlit.io/) ≥ 1.50 |
| Data manipulation | [Pandas](https://pandas.pydata.org/) ≥ 2.0, [NumPy](https://numpy.org/) ≥ 1.24 |
| Statistical testing | [SciPy](https://scipy.org/) ≥ 1.11 |
| Visualisation | [Plotly](https://plotly.com/python/) ≥ 5.18 |
| Machine Learning | [scikit-learn](https://scikit-learn.org/) ≥ 1.3 |

---

## 📊 Dataset

The dashboard uses **`Thales_Group_Manufacturing.csv`** (100,000 rows, 14 raw columns, 0 missing values, 0 duplicates, 50 machines, `01-01-2025` to `10-03-2025`):

| Column | Description |
|--------|-------------|
| `Date` / `Timestamp` | Record timestamp (`DD-MM-YYYY HH:MM:SS`) |
| `Machine_ID` | Machine identifier (1–50) |
| `Temperature_C` | Sensor temperature in °C |
| `Vibration_Hz` | Vibration frequency in Hz |
| `Power_Consumption_kW` | Power draw in kW |
| `Network_Latency_ms` | 6G network latency in ms |
| `Packet_Loss_%` | Network packet loss percentage |
| `Quality_Control_Defect_Rate_%` | QC defect rate |
| `Production_Speed_units_per_hr` | Production throughput (**Direct Rule Input**) |
| `Predictive_Maintenance_Score` | Maintenance readiness (0–1) |
| `Error_Rate_%` | Operational error rate (**Direct Rule Input**) |
| `Operation_Mode` | `Active` / `Idle` / `Maintenance` |
| `Efficiency_Status` | Target label — `High` / `Medium` / `Low` |

---

## 🚀 Getting Started

```bash
git clone https://github.com/Pranq-lgtm/Thales_Group_Manufacturing.git
cd Thales_Group_Manufacturing

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run streamlit_manufacturing_dashboard.py
```

The dashboard opens at **http://localhost:8501**.

---

## 📈 Validation Protocol & 3-Regime Ablation Results

- **Primary Split**: Stratified **80% / 20%** train–test holdout (`80,000` train / `20,000` untouched test, `random_state=42`).
- **Cross-Validation**: Stratified **5-Fold CV** strictly inside the **80% training split** (`StandardScaler` fitted per fold inside a scikit-learn `Pipeline`).
- **Gradient Boosting Implementation**: Uses scikit-learn `HistGradientBoostingClassifier` (`max_iter=100, learning_rate=0.1, max_depth=5, random_state=42`) — accurately labeled without conflating it with XGBoost, and fast enough for interactive 5-fold CV and permutation importance on 100k rows.
- **Additional Split Checks**: Chronological 80/20 (future unseen dates) and Machine-Grouped 80/20 (`GroupShuffleSplit`, 10 unseen machines).

| Feature Regime | Model | Test Acc (%) | Bal. Acc (%) | Macro F1 (%) | Macro ROC-AUC | 5-Fold CV Macro F1 |
|----------------|-------|-------------:|-------------:|-------------:|--------------:|-------------------:|
| **Full (17)** *(Rule Inputs)* | Random Forest (Class-Balanced) | 100.00 | 100.00 | 99.99 | 1.0000 | 99.97 ± 0.03% |
| **Full (17)** *(Rule Inputs)* | Gradient Boosting (HistGBDT) | 99.84 | 99.47 | 99.51 | 1.0000 | 99.48 ± 0.13% |
| **Full (17)** *(Rule Inputs)* | Logistic Regression (Pipeline) | 90.70 | 91.35 | 83.67 | 0.9811 | 84.27 ± 0.48% |
| **Proxy-Only (15)** *(Ratios Kept)* | Gradient Boosting (HistGBDT) | 98.52 | 96.83 | 96.26 | 0.9990 | 96.18 ± 0.31% |
| **Proxy-Only (15)** *(Ratios Kept)* | Random Forest (Class-Balanced) | 91.70 | 92.03 | 83.49 | 0.9878 | 82.85 ± 0.60% |
| **Proxy-Only (15)** *(Ratios Kept)* | Logistic Regression (Pipeline) | 87.37 | 88.93 | 78.78 | 0.9683 | 79.24 ± 0.47% |
| **Leak-Free (12)** *(Sensors & 6G)* | Random Forest (Class-Balanced) | 49.76 | 33.52 | 31.20 | 0.5019 | 31.49 ± 0.57% |
| **Leak-Free (12)** *(Sensors & 6G)* | Gradient Boosting (HistGBDT) | 77.83 | 33.33 | 29.18 | 0.5043 | 29.18 ± 0.00% |
| **Leak-Free (12)** *(Sensors & 6G)* | Logistic Regression (Pipeline) | 29.97 | 32.91 | 23.62 | 0.4953 | 22.87 ± 1.42% |
| **Reference** | Majority-Class Dummy | 77.83 | 33.33 | 29.18 | 0.5000 | 29.18 ± 0.00% |

> **Takeaway for Production**: For real-world deployment, target labels should be sourced from **downstream operational outcomes** (e.g., future shift OEE, unplanned downtime, or verified scrap logs) rather than contemporaneous threshold rules over input columns.

---

## 🔧 Engineered Features & Leakage Roles

| Feature | Formula | Role |
|---------|---------|------|
| **Sensor Stability Index** | `100 × (1 − 0.5 × T_norm − 0.5 × V_norm)` | Independent Sensor |
| **Network Reliability Score** | `100 × (1 − 0.5 × Lat_norm − 0.5 × PL_norm)` | Independent 6G |
| **Energy Efficiency Ratio** | `Production_Speed / Power_Consumption` | Indirect Proxy *(encodes Speed)* |
| **Error-to-Output Ratio** | `Error_Rate × 100 / Production_Speed` | Indirect Proxy *(encodes Speed & Error)* |
| **Total Fault-to-Output Ratio** | `(Error_Rate + Defect_Rate) × 100 / Production_Speed` | Indirect Proxy *(encodes Speed & Error)* |

---

## 📁 Project Structure

```
Thales_Group_Manufacturing/
├── streamlit_manufacturing_dashboard.py   # Main Streamlit application (5 tabs + audit)
├── Thales_Group_Manufacturing.csv         # Dataset (100K records, 50 machines)
├── requirements.txt                       # Python dependencies (incl. scipy)
├── screenshots/                           # Updated dashboard screenshots (all 5 tabs)
└── README.md                              # Project documentation & audit findings
```

---

## 📸 Screenshots

### Tab 1 — Efficiency Prediction & Benchmark
![Tab 1: Prediction Simulator, Leakage Advisory, Benchmark & Confusion Matrix](screenshots/01_prediction_benchmark.png)

### Tab 2 — Machine-Level Insights & Statistical Homogeneity
![Tab 2: Fleet Distribution, Binomial Control Chart & Machine Profiling](screenshots/02_machine_insights.png)

### Tab 3 — Explainability Panel (XAI)
![Tab 3: Model-Native Importance, Permutation Importance & Local Attribution](screenshots/03_explainability_xai.png)

### Tab 4 — Sensor & 6G Diagnostics
![Tab 4: Operation Modes, Phase Space, Correlation Heatmap & Hypothesis Tests](screenshots/04_sensor_6g_diagnostics.png)

### Tab 5 — Data Audit & Model Validation
![Tab 5: Rule Reconstruction & Train/CV/Test Protocol](screenshots/05_data_audit_validation.png)

![Tab 5: 3-Regime Leakage Ablation & Generalization Stress Tests](screenshots/06_ablation_validation.png)

---

## 📄 License

This project is provided under the [MIT License](LICENSE). Feel free to use, modify, and distribute.
