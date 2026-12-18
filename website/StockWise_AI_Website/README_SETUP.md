# StockWise AI – Phantom Stock-Out Detector

This project implements an ML-based solution for detecting suspicious retail inventory patterns using historical sales and inventory data. It generates ranked predictions and provides a Flask dashboard for visualization.

## 1. Project Setup

Extract the project folder and keep the original project structure.

Expected project layout:

```text
R1_Phantom_StockOut_Detector/
  data/
    daily_sales_inventory.parquet
    dev_truth.csv
  submission/
    R1_predictions.csv
    R1_predictions_dev.csv
  models/
  ml_model.py
  evaluate.py
  website/
    StockWise_AI_Website/
      app.py
      templates/
      static/
```

## 2. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- Flask
- HTML, CSS and JavaScript
- Chart.js

## 3. Dataset

- 25 Stores
- 800 SKUs
- 7,970,112 Records
- Date Range: 2025-04-01 to 2026-09-30
- Dataset: Synthetic Saffron Retail

## 4. Run the Website (PowerShell)

Open Terminal in:

`website/StockWise_AI_Website/`

Install dependencies:

```powershell
python -m pip install flask pandas pyarrow
```

Run the application:

```powershell
python app.py
```

Open the browser:

`http://127.0.0.1:5000`

## 5. Prediction Output

The final prediction file is:

`submission/R1_predictions.csv`

The output contains:

- date
- store_id
- sku_id
- rank
- confidence
- reason

The dashboard reads the available prediction CSV and displays the results.

## 6. Model Evaluation

Evaluation Metric: Precision@20

Best Development Score: **0.398774**

This score represents the best recorded development experiment. It is not the hidden-test score.

## 7. Important Notes

- The model analyzes historical sales and inventory patterns.
- The prediction workflow is designed to avoid future-data leakage.
- The dashboard displays existing predictions; it does not train the model.
- Historical sales and inventory details require the Parquet dataset.
- AWS hosting and S3 integration are not configured in the current version.

## 8. Future Scope

- AWS cloud deployment
- Real-time inventory monitoring
- Advanced anomaly detection
- Improved prediction accuracy

## Team Information

**Team Name:** CloudNova  
**Project Name:** StockWise AI  
**Competition:** Zenith AI Voyage  
**Challenge:** R1 – Phantom Stock-Out Detector