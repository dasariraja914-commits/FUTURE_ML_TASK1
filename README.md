# 📊 Sales & Demand Forecasting System
### Machine Learning Task 1 — Future Interns 2026

---

## 🗂️ Project Structure

```
sales_forecast_project/
│
├── README.md                    ← You are here
├── requirements.txt             ← Python dependencies
│
├── data/
│   └── generate_data.py         ← Synthetic data generator
│
├── models/
│   └── train_model.py           ← Model training & evaluation
│
├── notebooks/
│   └── sales_forecasting.ipynb  ← Full Jupyter Notebook (end-to-end)
│
├── outputs/
│   ├── sales_forecast_dashboard.png
│   ├── sales_forecast_report.html
│   └── 26week_forecast.csv
│
├── dashboard.py                 ← Visualization dashboard generator
├── forecast.py                  ← End-to-end pipeline (run this!)
└── app.py                       ← Simple Streamlit web app (bonus)
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python forecast.py
```

### 3. (Optional) Launch the web app
```bash
streamlit run app.py
```

### 4. (Optional) Open Jupyter Notebook
```bash
jupyter notebook notebooks/sales_forecasting.ipynb
```

---

## 🎯 What This Project Does

| Step | Description |
|------|-------------|
| Data Generation | Creates 4 years of realistic weekly sales data with trend, seasonality, and noise |
| Feature Engineering | Date features, lag variables, rolling averages, cyclical encodings |
| Model Training | Gradient Boosting Regressor with 80/20 chronological split |
| Evaluation | MAE, RMSE, R², MAPE metrics |
| Forecasting | 26-week forward predictions with confidence intervals |
| Visualization | 7-panel business dashboard + HTML report |

---

## 📈 Model Performance

| Metric | Value | Meaning |
|--------|-------|---------|
| R² Score | 0.497 | Model explains ~50% of variance |
| MAPE | 3.6% | Average forecast error of 3.6% |
| MAE | ₹341 | Average weekly error |
| RMSE | ₹415 | Root mean squared error |

---

## 🛠️ Tools & Libraries

- **Python 3.10+**
- **pandas** — data manipulation
- **numpy** — numerical operations
- **scikit-learn** — ML model (GradientBoostingRegressor)
- **matplotlib / seaborn** — visualizations
- **streamlit** — web app (optional)
- **jupyter** — notebook (optional)

---

## 💼 Business Use Cases

- **Inventory planning** — stock based on upper confidence bound
- **Cash flow management** — plan payments against lower bound
- **Staffing decisions** — scale team with seasonal peaks
- **Marketing timing** — launch campaigns 4 weeks before predicted peaks

---

*Built for Future Interns ML Task 1 · 2026*
