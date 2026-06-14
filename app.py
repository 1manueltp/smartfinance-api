from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import pickle
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

app = Flask(__name__)

# ============================================================
# Custom objects (WAJIB ada saat load model)
# ============================================================
class TemporalAttentionLayer(layers.Layer):
    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.W = layers.Dense(units, activation='tanh')
        self.V = layers.Dense(1, use_bias=False)

    def call(self, inputs):
        score = self.V(self.W(inputs))
        attention_weights = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(attention_weights * inputs, axis=1)
        return context, attention_weights

    def get_config(self):
        config = super().get_config()
        config.update({'units': self.units})
        return config

class SmartFinanceLoss(keras.losses.Loss):
    def __init__(self, delta=0.1, name='smart_finance_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        self.delta = delta

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        huber = tf.keras.losses.Huber(delta=self.delta)(y_true, y_pred)
        mae   = tf.reduce_mean(tf.abs(y_true - y_pred))
        return huber + 0.5 * mae

    def get_config(self):
        config = super().get_config()
        config.update({'delta': self.delta})
        return config

# ============================================================
# Load model, scaler, metadata
# ============================================================
MODEL_PATH    = 'model/smart_finance.keras'  # sesuaikan nama file
SCALER_PATH   = 'model/scaler.pkl'
METADATA_PATH = 'model/metadata.json'

model = keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        'TemporalAttentionLayer': TemporalAttentionLayer,
        'SmartFinanceLoss': SmartFinanceLoss
    }
)

with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

with open(METADATA_PATH, 'r') as f:
    metadata = json.load(f)

LOOKBACK      = metadata['lookback']       # 12
N_FEATURES    = metadata['n_features']     # 8
FEATURE_COLS  = metadata['feature_cols']
TARGET_COL    = 0  # index 'total_amount'

print(f"✅ Model loaded | Lookback: {LOOKBACK} | Features: {N_FEATURES}")

# ============================================================
# Fungsi preprocessing (sama persis dengan training)
# ============================================================
def preprocess(raw_transactions: list) -> np.ndarray:
    """
    raw_transactions: list of dict, contoh:
    [{"Year": 2024, "Month": 1, "Amount_Rupiah": 500000}, ...]
    """
    df = pd.DataFrame(raw_transactions)
    df['Amount_Rupiah'] = pd.to_numeric(df['Amount_Rupiah'], errors='coerce')
    df = df.dropna(subset=['Amount_Rupiah'])

    monthly = df.groupby(['Year', 'Month']).agg(
        total_amount=('Amount_Rupiah', 'sum'),
        jumlah_trx=('Amount_Rupiah', 'count'),
        rata_rata=('Amount_Rupiah', 'mean'),
        std_amount=('Amount_Rupiah', 'std')
    ).reset_index()

    monthly['ds'] = pd.to_datetime(
        dict(year=monthly['Year'], month=monthly['Month'], day=1)
    )
    monthly = monthly.sort_values('ds').reset_index(drop=True)
    monthly['std_amount'] = monthly['std_amount'].fillna(0)

    # Fitur tambahan
    monthly['month_sin'] = np.sin(2 * np.pi * monthly['Month'] / 12)
    monthly['month_cos'] = np.cos(2 * np.pi * monthly['Month'] / 12)
    monthly['rolling_3'] = monthly['total_amount'].shift(1).rolling(3).mean()
    monthly['rolling_6'] = monthly['total_amount'].shift(1).rolling(6).mean()
    monthly = monthly.dropna().reset_index(drop=True)

    data = monthly[FEATURE_COLS].values
    data_scaled = scaler.transform(data)

    return data_scaled, monthly

# ============================================================
# Routes
# ============================================================
@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "status": "API aktif",
        "model": "SmartFinance CNN+BiLSTM+Attention",
        "accuracy": f"{metadata['accuracy']}%"
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint utama: terima data transaksi, kembalikan prediksi bulan depan.

    Body JSON:
    {
      "transactions": [
        {"Year": 2024, "Month": 1, "Amount_Rupiah": 500000},
        {"Year": 2024, "Month": 1, "Amount_Rupiah": 250000},
        ...
      ]
    }
    """
    try:
        body = request.get_json()
        transactions = body.get('transactions', [])

        if not transactions:
            return jsonify({"status": "error", "pesan": "Field 'transactions' kosong"}), 400

        data_scaled, monthly = preprocess(transactions)

        if len(data_scaled) < LOOKBACK:
            return jsonify({
                "status": "error",
                "pesan": f"Data tidak cukup. Butuh minimal {LOOKBACK} bulan, dapat {len(data_scaled)} bulan."
            }), 400

        # Ambil 12 bulan terakhir
        last_seq = data_scaled[-LOOKBACK:]
        inp = last_seq[np.newaxis, :, :]  # shape: (1, 12, 8)

        # Prediksi
        pred_scaled = model.predict(inp, verbose=0)[0, 0]
        dummy = np.zeros((1, N_FEATURES))
        dummy[0, TARGET_COL] = pred_scaled
        pred_real = scaler.inverse_transform(dummy)[0, TARGET_COL]

        # Info bulan yang diprediksi
        last_date = monthly['ds'].iloc[-1]
        next_month = last_date + pd.DateOffset(months=1)

        return jsonify({
            "status": "success",
            "prediksi_bulan": next_month.strftime("%B %Y"),
            "prediksi_pengeluaran": round(float(pred_real), 2),
            "formatted": f"Rp {pred_real:,.2f}"
        })

    except Exception as e:
        return jsonify({"status": "error", "pesan": str(e)}), 500


@app.route('/predict/multi', methods=['POST'])
def predict_multi():
    """
    Prediksi N bulan ke depan.

    Body JSON:
    {
      "transactions": [...],
      "n_months": 6
    }
    """
    try:
        body = request.get_json()
        transactions = body.get('transactions', [])
        n_months = int(body.get('n_months', 6))

        data_scaled, monthly = preprocess(transactions)

        if len(data_scaled) < LOOKBACK:
            return jsonify({
                "status": "error",
                "pesan": f"Butuh minimal {LOOKBACK} bulan data."
            }), 400

        current_seq = data_scaled[-LOOKBACK:].copy()
        predictions = []
        last_date = monthly['ds'].iloc[-1]

        for i in range(n_months):
            inp = current_seq[np.newaxis, :, :]
            pred_scaled = model.predict(inp, verbose=0)[0, 0]
            dummy = np.zeros((1, N_FEATURES))
            dummy[0, TARGET_COL] = pred_scaled
            pred_real = scaler.inverse_transform(dummy)[0, TARGET_COL]

            next_date = last_date + pd.DateOffset(months=i + 1)
            predictions.append({
                "bulan": next_date.strftime("%B %Y"),
                "prediksi_pengeluaran": round(float(pred_real), 2),
                "formatted": f"Rp {pred_real:,.2f}"
            })

            new_row = current_seq[-1].copy()
            new_row[TARGET_COL] = pred_scaled
            current_seq = np.vstack([current_seq[1:], new_row])

        return jsonify({
            "status": "success",
            "n_months": n_months,
            "prediksi": predictions
        })

    except Exception as e:
        return jsonify({"status": "error", "pesan": str(e)}), 500


import os

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)