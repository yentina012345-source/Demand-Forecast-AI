
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Demand Forecast AI",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Demand Forecast AI")
st.caption("AI-Powered Demand Forecasting & Inventory Analysis")

# โหลดข้อมูล
try:
    saved = joblib.load("demand_ai_model.pkl")
    df = pd.read_csv("demand_forecast_dataset.csv")
    df["date"] = pd.to_datetime(df["date"])

    models = saved["models"]
    features = saved["features"]

except Exception as e:
    st.error(f"ไม่สามารถโหลดข้อมูลได้: {e}")
    st.stop()

st.success("เชื่อมต่อ AI และฐานข้อมูลสำเร็จ")

# เลือกสินค้า
product = st.selectbox(
    "เลือกสินค้า",
    sorted(df["product"].unique())
)

days = st.selectbox(
    "ระยะเวลาคาดการณ์",
    [7, 14, 30]
)

stock = st.number_input(
    "จำนวนสินค้าคงคลังปัจจุบัน",
    min_value=0,
    value=100
)

# แสดงข้อมูลย้อนหลัง
history = df[df["product"] == product].copy()
history = history.sort_values("date")

model = models[product]
predictions = []
future_history = history["units_sold"].tolist()
last_date = history["date"].max()

for i in range(days):
    next_date = last_date + pd.Timedelta(days=i+1)

    row = {
        "lag_1": future_history[-1],
        "lag_7": future_history[-7],
        "lag_14": future_history[-14],
        "lag_28": future_history[-28],
        "rolling_mean_7": sum(future_history[-7:]) / 7,
        "day_of_week": next_date.dayofweek,
        "month": next_date.month,
        "is_promo": 0,
        "is_weekend": int(next_date.dayofweek >= 5),
        "festival": int(next_date.month in [4, 12])
    }

    X = pd.DataFrame([row])[features]
    prediction = max(0, round(model.predict(X)[0]))

    predictions.append({
        "date": next_date,
        "forecast": prediction
    })

    future_history.append(prediction)

forecast = pd.DataFrame(predictions)

# สรุปผล
total = int(forecast["forecast"].sum())
average = round(forecast["forecast"].mean(), 1)
remaining = stock - total

st.subheader("ผลการวิเคราะห์")

c1, c2, c3 = st.columns(3)
c1.metric("ยอดขายคาดการณ์", f"{total:,} ชิ้น")
c2.metric("ยอดขายเฉลี่ย/วัน", f"{average} ชิ้น")
c3.metric("สต็อกหลังขาย", f"{remaining:,} ชิ้น")

# กราฟ
st.subheader("กราฟคาดการณ์ความต้องการสินค้า")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(
    forecast["date"],
    forecast["forecast"],
    marker="o"
)
ax.set_xlabel("Date")
ax.set_ylabel("Predicted Sales")
ax.grid(True)

st.pyplot(fig)

# ตาราง
st.subheader("รายละเอียดการคาดการณ์")
st.dataframe(forecast, use_container_width=True)

# วิเคราะห์สต็อก
st.subheader("Inventory Analysis")

if remaining < 0:
    st.error("มีความเสี่ยงสินค้าขาดสต็อก")
elif remaining < average * 3:
    st.warning("ควรเตรียมสั่งซื้อสินค้าเพิ่มเติม")
else:
    st.success("ปริมาณสินค้าคงคลังเพียงพอ")

st.caption("หมายเหตุ: ผลลัพธ์มาจากโมเดลที่ฝึกด้วยข้อมูลจำลอง")
