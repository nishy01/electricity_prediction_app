import os
import pickle
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LSTM_MODEL_PATH = os.path.join(BASE_DIR, "lstm_model.keras")
GRU_MODEL_PATH = os.path.join(BASE_DIR, "gru_model.keras")
SUMMARY_PATH = os.path.join(BASE_DIR, "summary_data.pkl")

FEATURE_COLS = [
    "Voltage",
    "Global_reactive_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "Hour",
    "Day_of_week",
    "Month",
]

st.set_page_config(
    page_title="Household Electricity Consumption Prediction",
    layout="wide",
)

st.title("Household Electricity Consumption Prediction")
st.write("Predict Global Active Power (kW) from household electrical readings using LSTM and GRU models.")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def predict_lstm_numpy(x_scaled_2d, weights):
    W_x, W_h, b_lstm, W_d1, b_d1, W_d2, b_d2 = weights
    units = W_h.shape[0]
    z = np.dot(x_scaled_2d, W_x) + b_lstm
    i = sigmoid(z[:, :units])
    f = sigmoid(z[:, units : 2 * units])
    c = i * np.tanh(z[:, 2 * units : 3 * units])
    o = sigmoid(z[:, 3 * units :])
    h = o * np.tanh(c)
    d1 = np.maximum(0.0, np.dot(h, W_d1) + b_d1)
    out = np.dot(d1, W_d2) + b_d2
    return float(out[0, 0])


def predict_gru_numpy(x_scaled_2d, weights):
    W_x, W_h, b_gru, W_d1, b_d1, W_d2, b_d2 = weights
    units = W_h.shape[0]
    input_bias = b_gru[0] if b_gru.ndim == 2 else b_gru
    x_proj = np.dot(x_scaled_2d, W_x) + input_bias
    z = sigmoid(x_proj[:, :units])
    r = sigmoid(x_proj[:, units : 2 * units])
    hh = np.tanh(x_proj[:, 2 * units :])
    h = (1.0 - z) * hh
    d1 = np.maximum(0.0, np.dot(h, W_d1) + b_d1)
    out = np.dot(d1, W_d2) + b_d2
    return float(out[0, 0])


@st.cache_resource
def load_data():
    if not os.path.exists(SUMMARY_PATH):
        from train import train_and_save
        return train_and_save()

    with open(SUMMARY_PATH, "rb") as f:
        summary = pickle.load(f)

    if "lstm_metrics" not in summary:
        from train import train_and_save
        return train_and_save()

    lstm_model = None
    gru_model = None
    if os.path.exists(LSTM_MODEL_PATH) and os.path.exists(GRU_MODEL_PATH):
        try:
            os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
            from tensorflow import keras
            lstm_model = keras.models.load_model(LSTM_MODEL_PATH)
            gru_model = keras.models.load_model(GRU_MODEL_PATH)
        except Exception:
            pass

    return lstm_model, gru_model, summary


lstm_model, gru_model, summary = load_data()
medians = summary["medians"]
lstm_metrics = summary.get("lstm_metrics", summary["metrics"])
gru_metrics = summary.get("gru_metrics", summary["metrics"])

st.subheader("Power Prediction")

model_choice = st.selectbox("Select Model", ["GRU", "LSTM"])

col1, col2, col3 = st.columns(3)

with col1:
    voltage = st.number_input("Voltage (V)", min_value=220.0, max_value=255.0, value=float(medians["Voltage"]), step=0.5)
    reactive_power = st.number_input("Global Reactive Power (kW)", min_value=0.0, max_value=1.5, value=float(medians["Global_reactive_power"]), step=0.02)

with col2:
    sub_1 = st.number_input("Sub-metering 1 - Kitchen (Wh)", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
    sub_2 = st.number_input("Sub-metering 2 - Laundry (Wh)", min_value=0.0, max_value=100.0, value=1.0, step=1.0)
    sub_3 = st.number_input("Sub-metering 3 - Heater & AC (Wh)", min_value=0.0, max_value=50.0, value=17.0, step=1.0)

with col3:
    hour = st.slider("Hour of Day", 0, 23, 18)
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_of_week = days.index(st.selectbox("Day of Week", days))
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    month = months.index(st.selectbox("Month", months, index=10)) + 1

if st.button("Predict"):
    input_df = pd.DataFrame(
        [[voltage, reactive_power, sub_1, sub_2, sub_3, hour, day_of_week, month]],
        columns=FEATURE_COLS,
    )
    x_scaled = summary["scaler"].transform(input_df).astype(np.float32)
    x_3d = x_scaled.reshape((1, 1, len(FEATURE_COLS)))

    if model_choice == "LSTM":
        if lstm_model is not None:
            pred_kw = float(lstm_model.predict(x_3d, verbose=0)[0, 0])
        else:
            pred_kw = predict_lstm_numpy(x_scaled, summary["lstm_weights"])
    else:
        if gru_model is not None:
            pred_kw = float(gru_model.predict(x_3d, verbose=0)[0, 0])
        else:
            pred_kw = predict_gru_numpy(x_scaled, summary["gru_weights"])

    pred_kw = max(0.0, pred_kw)
    st.info(f"Predicted Global Active Power ({model_choice}): **{pred_kw:.3f} kW**")

st.divider()

st.subheader("Model Evaluation")

m1, m2 = st.columns(2)
with m1:
    st.markdown("**GRU Model**")
    st.write(f"- R² Score: {gru_metrics['R2']:.3f}")
    st.write(f"- MAE: {gru_metrics['MAE']:.3f} kW")
    st.write(f"- RMSE: {gru_metrics['RMSE']:.3f} kW")

with m2:
    st.markdown("**LSTM Model**")
    st.write(f"- R² Score: {lstm_metrics['R2']:.3f}")
    st.write(f"- MAE: {lstm_metrics['MAE']:.3f} kW")
    st.write(f"- RMSE: {lstm_metrics['RMSE']:.3f} kW")

if st.checkbox("Show sample dataset rows"):
    st.dataframe(summary["head_df"])

st.subheader("Charts")
tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Training Loss", "Correlation Matrix"])

with tab1:
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(summary["sample_index"], summary["sample_actual"], label="Actual", color="black", alpha=0.7)
    if "sample_pred_gru" in summary:
        ax1.plot(summary["sample_index"], summary["sample_pred_gru"], label="GRU Predicted", color="blue", linestyle="--", alpha=0.8)
    ax1.plot(summary["sample_index"], summary.get("sample_pred_lstm", summary["sample_pred"]), label="LSTM Predicted", color="red", linestyle=":", alpha=0.8)
    ax1.set_title("Actual vs Predicted Global Active Power (Test Set Sample)")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Global Active Power (kW)")
    ax1.legend()
    st.pyplot(fig1)

with tab2:
    if "lstm_history" in summary and "gru_history" in summary:
        fig2, (ax_l, ax_g) = plt.subplots(1, 2, figsize=(12, 4))
        epochs = range(1, len(summary["lstm_history"]["loss"]) + 1)

        ax_g.plot(epochs, summary["gru_history"]["loss"], label="Train Loss")
        ax_g.plot(epochs, summary["gru_history"]["val_loss"], label="Val Loss")
        ax_g.set_title("GRU Loss (MSE)")
        ax_g.set_xlabel("Epoch")
        ax_g.legend()

        ax_l.plot(epochs, summary["lstm_history"]["loss"], label="Train Loss")
        ax_l.plot(epochs, summary["lstm_history"]["val_loss"], label="Val Loss")
        ax_l.set_title("LSTM Loss (MSE)")
        ax_l.set_xlabel("Epoch")
        ax_l.legend()

        plt.tight_layout()
        st.pyplot(fig2)

with tab3:
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    sns.heatmap(summary["corr_matrix"], annot=True, cmap="coolwarm", fmt=".2f", ax=ax3)
    ax3.set_title("Feature Correlation Matrix")
    st.pyplot(fig3)
