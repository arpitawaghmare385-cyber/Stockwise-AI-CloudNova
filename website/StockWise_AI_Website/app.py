from pathlib import Path
import os
import pandas as pd
from flask import Flask, render_template, request, abort, jsonify

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)

# Keep the website folder inside the R1 project root, or set STOCKWISE_PROJECT_ROOT.
PROJECT = Path(os.getenv("STOCKWISE_PROJECT_ROOT", ROOT.parent.parent)).resolve()
PREDICTION_CANDIDATES = [
    PROJECT / "submission" / "R1_predictions.csv",
    PROJECT / "submission" / "R1_predictions_dev.csv",
    PROJECT / "submission_n5" / "R1_predictions_dev.csv",
    PROJECT / "submission_n5" / "R1_predictions.csv",
]
DATA_FILE = PROJECT / "data" / "daily_sales_inventory.parquet"
SKU_META_CANDIDATES = [
    PROJECT / "data" / "sku_metadata.csv",
    PROJECT / "data" / "sku_master.csv",
    PROJECT / "data" / "sku_info.csv",
]

def find_predictions():
    for p in PREDICTION_CANDIDATES:
        if p.exists():
            try:
                d = pd.read_csv(p)
                if not d.empty and {"date", "store_id", "sku_id"}.issubset(d.columns):
                    d["date"] = pd.to_datetime(d["date"], errors="coerce")
                    d = d.dropna(subset=["date"])
                    d["store_id"] = d["store_id"].astype(str)
                    d["sku_id"] = d["sku_id"].astype(str)
                    return d, p
            except Exception:
                pass
    return pd.DataFrame(columns=["date","store_id","sku_id"]), None

def get_prediction_data():
    d, p = find_predictions()
    if p is None:
        return d, None
    return d, p

def load_sku_meta():
    for p in SKU_META_CANDIDATES:
        if p.exists():
            try:
                return pd.read_csv(p)
            except Exception:
                continue
    return pd.DataFrame()

def safe_num(v, default=0.0):
    try:
        x = float(v)
        return x if pd.notna(x) else default
    except Exception:
        return default

def get_sales_history(store, sku):
    if not DATA_FILE.exists():
        return pd.DataFrame()
    try:
        # Filtered Parquet read avoids loading the full retail dataset into RAM.
        d = pd.read_parquet(
            DATA_FILE,
            columns=["date", "store_id", "sku_id", "units_sold", "on_hand_eod"],
            filters=[("store_id", "==", store), ("sku_id", "==", sku)]
        )
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
        return d.dropna(subset=["date"]).sort_values("date")
    except Exception:
        return pd.DataFrame()

@app.route("/")
def dashboard():
    predictions, source = get_prediction_data()
    store_filter = request.args.get("store", "")
    date_filter = request.args.get("date", "")
    d = predictions.copy()
    if store_filter:
        d = d[d["store_id"] == store_filter]
    if date_filter:
        d = d[d["date"].dt.strftime("%Y-%m-%d") == date_filter]

    stores = sorted(predictions["store_id"].dropna().unique().tolist()) if not predictions.empty else []
    dates = sorted(predictions["date"].dt.strftime("%Y-%m-%d").dropna().unique().tolist()) if not predictions.empty else []
    total_alerts = len(d)
    total_stores = d["store_id"].nunique() if not d.empty else 0
    total_skus = d["sku_id"].nunique() if not d.empty else 0
    type_counts = {}
    if "predicted_type" in d.columns and not d.empty:
        type_counts = d["predicted_type"].fillna("Unclassified").value_counts().to_dict()
    recent = d.sort_values(["date","store_id","rank"] if "rank" in d.columns else ["date","store_id"],
                           ascending=[False, True, True] if "rank" in d.columns else [False, True]).head(100)
    if not recent.empty:
        recent = recent.copy()
        recent["date"] = recent["date"].dt.strftime("%Y-%m-%d")
        if "confidence" in recent:
            recent["confidence_display"] = recent["confidence"].apply(lambda x: f"{safe_num(x)*100:.1f}%")
        else:
            recent["confidence_display"] = "—"
    return render_template(
        "dashboard.html", alerts=recent.to_dict("records"), stores=stores, dates=dates,
        selected_store=store_filter, selected_date=date_filter,
        total_alerts=total_alerts, total_stores=total_stores, total_skus=total_skus,
        type_counts=type_counts, source=source.name if source else None,
        data_exists=DATA_FILE.exists()
    )

@app.route("/alert/<store>/<sku>")
def alert_detail(store, sku):
    predictions, _ = get_prediction_data()
    matches = predictions[(predictions["store_id"] == store) & (predictions["sku_id"] == sku)]
    if matches.empty:
        abort(404)
    row = matches.sort_values("date").iloc[-1]
    hist = get_sales_history(store, sku)
    chart = {
        "dates": hist["date"].dt.strftime("%Y-%m-%d").tolist() if not hist.empty else [],
        "sales": hist["units_sold"].fillna(0).astype(float).tolist() if not hist.empty else [],
        "stock": hist["on_hand_eod"].fillna(0).astype(float).tolist() if not hist.empty else []
    }
    reason = str(row.get("reason", "No explanation supplied in prediction file."))
    confidence = safe_num(row.get("confidence", 0))
    ptype = str(row.get("predicted_type", "Not classified"))
    return render_template("detail.html", store=store, sku=sku, row=row.to_dict(),
                           reason=reason, confidence=confidence, ptype=ptype, chart=chart,
                           history_available=not hist.empty)

@app.route("/download")
def download_predictions():
    from flask import send_file
    from io import BytesIO

    d, source = get_prediction_data()

    if source is None:
        abort(404)

    store_filter = request.args.get("store", "")
    date_filter = request.args.get("date", "")

    if store_filter:
        d = d[d["store_id"] == store_filter]

    if date_filter:
        d = d[d["date"].dt.strftime("%Y-%m-%d") == date_filter]

    output = BytesIO()
    output.write(d.to_csv(index=False).encode("utf-8"))
    output.seek(0)

    return send_file(
        output,
        as_attachment=True,
        download_name="StockWise_R1_predictions.csv",
        mimetype="text/csv"
    )

@app.route("/health")
def health():
    d, p = get_prediction_data()
    return jsonify({"status":"ok", "prediction_file":str(p) if p else None,
                    "prediction_rows":len(d), "parquet_available":DATA_FILE.exists()})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", 5000)), debug=True)
