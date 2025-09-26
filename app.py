# app.py  — HemoCast: Cardiac Forecast & O-neg Rotation (with uncertainty bands)

import pandas as pd, numpy as np
import streamlit as st
from datetime import timedelta

st.set_page_config(page_title="HemoCast – Cardiac Forecast & O-neg Rotation", layout="wide")
st.title("HemoCast – Cardiac Forecast & O-neg Rotation")
st.caption("Upload movement logs (+ optional theatre list). Get 30-day forecasts with uncertainty and rotation alerts.")

# --- Install deps on Streamlit Cloud if needed
def ensure_pkg(name):
    try:
        __import__(name)
    except:
        import subprocess, sys
        st.info(f"Installing {name}…")
        subprocess.run([sys.executable, "-m", "pip", "install", name, "-q"], check=True)

ensure_pkg("prophet")
ensure_pkg("xgboost")
# Matplotlib for the uncertainty band plot
try:
    import matplotlib
except:
    ensure_pkg("matplotlib")

from prophet import Prophet
import xgboost as xgb
import matplotlib.pyplot as plt

# ------------------ Uploads ------------------
mv_file = st.file_uploader("Upload movements.csv", type=["csv"])
ap_file = st.file_uploader("Upload appointments.csv (optional)", type=["csv"])

if mv_file is None:
    st.stop()

mov = pd.read_csv(mv_file)
mov.columns = [c.lower() for c in mov.columns]
req = {"transaction_datetime","transaction_type","location","ward","unit_id",
       "component","blood_group","expiry_datetime","attributes"}
missing = req - set(mov.columns)
if missing:
    st.error(f"'movements.csv' missing columns: {sorted(missing)}")
    st.stop()

# Parse & basic features
mov["transaction_datetime"] = pd.to_datetime(mov["transaction_datetime"], errors="coerce")
mov["expiry_datetime"] = pd.to_datetime(mov["expiry_datetime"], errors="coerce")
mov["date"] = pd.to_datetime(mov["transaction_datetime"].dt.date)
# If user uploaded normalized file, these will be RBC/PLT/FFP; otherwise keep as-is
mov["component"] = mov["component"].astype(str).str.upper().str.strip()
mov["blood_group"] = mov["blood_group"].astype(str).str.title().str.strip()
mov["ward"] = mov["ward"].astype(str)

# Optional appointments
apps = None
if ap_file:
    apps = pd.read_csv(ap_file)
    apps.columns = [c.lower() for c in apps.columns]
    if {"date","ward"}.issubset(apps.columns):
        apps["date"] = pd.to_datetime(apps["date"])
    else:
        st.warning("appointments.csv should have at least: date, ward. Skipping.")
        apps = None

# ------------------ Filters (Cardiac default) ------------------
default_ward = "Cardiac Theatres"
all_wards = sorted(mov["ward"].dropna().unique().tolist())
if default_ward not in all_wards and all_wards:
    default_ward = all_wards[0]

components_available = sorted(mov["component"].dropna().unique().tolist())
# prefer simple labels if present
preferred_order = ["RBC","PLT","FFP"]
first_available = next((c for c in preferred_order if c in components_available), (components_available[0] if components_available else "RBC"))

c1, c2 = st.columns(2)
ward_sel = c1.selectbox("Ward", all_wards, index=all_wards.index(default_ward) if default_ward in all_wards else 0)
comp_sel = c2.selectbox("Component", components_available, index=components_available.index(first_available) if first_available in components_available else 0)

# ------------------ Demand (Prophet) ------------------
mov_in = mov[mov["transaction_type"].str.lower().eq("move in")]
daily = (mov_in.query("ward == @ward_sel and component == @comp_sel")
               .groupby("date").size().rename("units").reset_index())

if daily.empty:
    st.warning("No Move In rows for this selection.")
    st.stop()

# Make daily continuous & merge appointments for regressors
date_index = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
dfd = (daily.set_index("date").reindex(date_index).rename_axis("date").reset_index())
dfd["units"] = dfd["units"].fillna(0)

if apps is not None:
    exog = (apps[apps["ward"]==ward_sel].drop_duplicates(subset=["date"]).set_index("date"))
    dfd = dfd.merge(exog, how="left", left_on="date", right_index=True)
    for col in dfd.columns:
        if col not in ["date","units"]:
            if pd.api.types.is_numeric_dtype(dfd[col]):
                dfd[col] = dfd[col].fillna(0)
            else:
                dfd[col] = dfd[col].ffill()

prophet_df = dfd.rename(columns={"date":"ds","units":"y"}).sort_values("ds").reset_index(drop=True)

m = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False, changepoint_prior_scale=0.2)
for col in prophet_df.columns:
    if col not in ["ds","y"] and pd.api.types.is_numeric_dtype(prophet_df[col]):
        m.add_regressor(col)
m.fit(prophet_df)

future = m.make_future_dataframe(periods=30, freq="D")
if apps is not None:
    # Forward-fill last known exogenous values
    last_exog = prophet_df.drop(columns=["y"]).set_index("ds")
    future = future.merge(last_exog, how="left", left_on="ds", right_index=True)
    for col in future.columns:
        if col != "ds" and col in last_exog.columns:
            future[col] = future[col].ffill().fillna(0)

fcst = m.predict(future)
for c in ["yhat","yhat_lower","yhat_upper"]:
    fcst[c] = fcst[c].clip(lower=0)

# ------------------ Expiry risk (XGBoost or rules fallback) ------------------
fe = mov.copy()
fe["days_to_expiry_at_move"] = (fe["expiry_datetime"] - fe["transaction_datetime"]).dt.total_seconds()/86400
fe["is_o_neg"] = fe["blood_group"].str.upper().eq("O NEG").astype(int)
fe["is_rbc"] = fe["component"].str.contains("RBC|RED", case=False, regex=True).astype(int)
fe["weekday"] = fe["transaction_datetime"].dt.weekday
fe["hour"] = fe["transaction_datetime"].dt.hour
fe["in_theatres"] = fe["ward"].str.upper().str.contains("THEATRE|CARDIAC").fillna(False).astype(int)
fe["in_ae"] = fe["ward"].str.upper().str.contains("A&E|ED|EMERGENCY").fillna(False).astype(int)

# Label from explicit 'Expired' events if present
expired_units = (fe[fe["transaction_type"].str.lower().eq("expired")]
                 .groupby("unit_id").size().rename("expired_flag").reset_index())
fe = fe.merge(expired_units, on="unit_id", how="left")
fe["expired_flag"] = fe["expired_flag"].fillna(0).astype(int)

score_df = fe[(fe["transaction_type"].str.lower()=="move in") & (fe["ward"]==ward_sel)].copy()
features = ["days_to_expiry_at_move","is_o_neg","is_rbc","weekday","hour","in_theatres","in_ae"]
X = score_df[features].fillna(0)
y = score_df["expired_flag"]

if y.nunique() >= 2:
    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, objective="binary:logistic",
        eval_metric="logloss", n_jobs=2
    )
    model.fit(X, y)
    score_df["risk_p"] = model.predict_proba(X)[:,1]
else:
    # Fallback rules when no labeled expiries available
    score_df["risk_p"] = np.where(
        (score_df["days_to_expiry_at_move"] <= 5) |
        ((score_df["is_o_neg"]==1) & (score_df["days_to_expiry_at_move"] <= 5)),
        0.7, 0.1
    )

score_df["risk_band"] = pd.cut(score_df["risk_p"], [-0.01,0.2,0.5,0.8,1.0], labels=["Low","Medium","High","Critical"])
score_df["rotate_today"] = (
    (score_df["days_to_expiry_at_move"] <= 5) |
    ((score_df["is_o_neg"]==1) & (score_df["days_to_expiry_at_move"] <= 5)) |
    (score_df["risk_band"].isin(["High","Critical"]))
)

# ------------------ UI ------------------
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Forecast (Cardiac)", "🧊 Rotate Today", "🅾️ O-neg Priority", "📈 KPIs"])

with tab1:
    st.subheader(f"30-day forecast — {ward_sel} / {comp_sel}")
    hist = prophet_df[["ds","y"]].set_index("ds")
    fc = fcst.set_index("ds")[["yhat","yhat_lower","yhat_upper"]]

    # === Uncertainty-band plot ===
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(hist.index, hist["y"], label="History", color="blue")
    ax.plot(fc.index, fc["yhat"], label="Forecast (yhat)", color="orange")
    ax.fill_between(fc.index, fc["yhat_lower"], fc["yhat_upper"],
                    color="orange", alpha=0.2, label="Uncertainty range")
    ax.set_ylabel("Units")
    ax.set_title(f"30-day forecast — {ward_sel} / {comp_sel}")
    ax.legend()
    st.pyplot(fig)

    cA, cB, cC = st.columns(3)
    cA.metric("Demand tomorrow (median)", f"{fc['yhat'].iloc[-30]:.1f}")
    cB.metric("Peak next 7 days", f"{fc['yhat'].iloc[-7:].max():.1f}")
    cC.metric("Avg next 7 days", f"{fc['yhat'].iloc[-7:].mean():.1f}")
    st.caption("Forecast shows uncertainty band (yhat_lower–yhat_upper). Counts clipped at 0.")

with tab2:
    st.subheader("Rotate-today candidates (≤5 days or High/Critical ML risk)")
    show_cols = ["transaction_datetime","unit_id","component","blood_group",
                 "days_to_expiry_at_move","risk_band","risk_p","location","ward"]
    cand = score_df.query("rotate_today == True").sort_values(
        ["is_o_neg","risk_band","days_to_expiry_at_move"], ascending=[False, False, True]
    )
    st.dataframe(cand[show_cols], use_container_width=True)

with tab3:
    st.subheader("O-neg spotlight (Cardiac)")
    omeg = score_df[score_df["is_o_neg"]==1].copy()
    omeg["near_expiry"] = omeg["days_to_expiry_at_move"] <= 5
    omeg_candidates = omeg[(omeg["near_expiry"]) | (omeg["risk_band"].isin(["High","Critical"]))]
    st.write(f"Total O-neg in {ward_sel}: {len(omeg)}")
    st.write(f"O-neg ≤5 days or High/Critical risk: {len(omeg_candidates)}")
    st.dataframe(omeg_candidates[show_cols], use_container_width=True)
    st.caption("Action: reassign O-neg with ≤5 days to higher-turnover areas or urgent cases.")

with tab4:
    st.subheader("Savings (simulated)")
    unit_cost_rbc = 130
    rotate_rbc = cand["component"].str.contains("RBC", case=False, na=False).sum()
    st.metric("Rotate-today (RBC)", rotate_rbc)
    st.metric("Estimated £ saved (RBC)", f"£{rotate_rbc*unit_cost_rbc:,}")
    st.caption("For exact savings, connect actual outcomes (Issued/Expired).")
