
import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import time
import threading
import smtplib
import logging
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import datetime
import plotly.graph_objs as go

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Load config from environment variables
API_KEY = os.environ.get("ALPACA_API_KEY", "")
API_SECRET = os.environ.get("ALPACA_API_SECRET", "")
SMTP_EMAIL = os.environ.get("SMTP_EMAIL", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
RECIPIENT_EMAIL = os.environ.get("RECIPIENT_EMAIL", "")
SLACK_URL = os.environ.get("SLACK_WEBHOOK_URL", "")
DISCORD_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

# User tiers with hashed passwords (set via environment variables)
# Generate hashes: python -c "import bcrypt; print(bcrypt.hashpw(b'yourpass', bcrypt.gensalt()).decode())"
USER_TIERS = {
    "admin": {"pass_hash": os.environ.get("ADMIN_PASSWORD_HASH", ""), "tier": "Admin"},
    "pro": {"pass_hash": os.environ.get("PRO_PASSWORD_HASH", ""), "tier": "Pro"},
    "free": {"pass_hash": os.environ.get("FREE_PASSWORD_HASH", ""), "tier": "Free"},
}

st.set_page_config(page_title="Alpaca AI Bot", layout="wide")

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_tier = "Free"


def verify_password(plain_password, hashed_password):
    try:
        import bcrypt
        return bcrypt.checkpw(plain_password.encode(), hashed_password.encode())
    except Exception:
        logger.error("bcrypt not installed or hash invalid. Run: pip install bcrypt")
        return False


def login():
    st.title("Login to Alpaca Bot")
    user = st.text_input("Username")
    pw = st.text_input("Password", type="password")
    if st.button("Login"):
        if user in USER_TIERS and USER_TIERS[user]["pass_hash"]:
            if verify_password(pw, USER_TIERS[user]["pass_hash"]):
                st.session_state.logged_in = True
                st.session_state.user_tier = USER_TIERS[user]["tier"]
                logger.info("User '%s' logged in (tier: %s)", user, USER_TIERS[user]["tier"])
            else:
                st.error("Invalid login.")
        else:
            st.error("Invalid login.")


if not st.session_state.logged_in:
    login()
    st.stop()

st.title("Alpaca AI Trading Bot")
st.markdown(f"**Plan Tier:** `{st.session_state.user_tier}`")

col1, col2 = st.columns(2)
with col1:
    stock = st.text_input("Stock Symbol", value="AAPL")
    strategy = st.selectbox("Strategy", ["RandomForest", "MarkovChain"])
with col2:
    days_back = st.slider("Backtest Days", 30, 365, 90)
    show_chart = st.checkbox("Show Chart", True)


@st.cache_data(show_spinner=False)
def get_data(symbol, days):
    end = datetime.datetime.today()
    start = end - datetime.timedelta(days=days)
    return yf.download(symbol, start=start)


df = get_data(stock, days_back)


def run_random_forest(df):
    df["Return"] = df["Close"].pct_change()
    df["Direction"] = (df["Return"] > 0).astype(int)
    df["Lag1"] = df["Return"].shift(1)
    df["Lag2"] = df["Return"].shift(2)
    df.dropna(inplace=True)
    X = df[["Lag1", "Lag2"]]
    y = df["Direction"]

    # Fix: proper train/test split to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predict on entire dataset for visualization, but model was trained on train only
    df["Prediction"] = model.predict(X)
    df["BuySignal"] = df["Prediction"].shift(1)
    return df


def run_markov_chain(df):
    df["Signal"] = (df["Close"] > df["Close"].shift(1)).astype(int)
    df.dropna(inplace=True)

    # Build transition matrix
    mat = np.zeros((2, 2))
    for i in range(1, len(df)):
        mat[df["Signal"].iloc[i - 1], df["Signal"].iloc[i]] += 1
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    probs = mat / row_sums

    # Fix: generate per-row buy signals based on previous day's state
    buy_signals = []
    for i in range(len(df)):
        if i == 0:
            buy_signals.append(0)
        else:
            prev_state = df["Signal"].iloc[i - 1]
            # Buy if probability of next day going up > 0.5
            buy_signals.append(int(probs[prev_state][1] > 0.5))
    df["BuySignal"] = buy_signals
    return df


def place_trade(symbol, qty=10):
    if not API_KEY or not API_SECRET:
        logger.error("Alpaca API credentials not configured")
        return {"error": "API credentials not configured. Set ALPACA_API_KEY and ALPACA_API_SECRET."}
    headers = {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET,
    }
    payload = {
        "symbol": symbol,
        "qty": qty,
        "side": "buy",
        "type": "market",
        "time_in_force": "gtc",
    }
    try:
        resp = requests.post(
            "https://paper-api.alpaca.markets/v2/orders",
            json=payload,
            headers=headers,
            timeout=10,
        )
        resp.raise_for_status()
        logger.info("Trade placed for %s (qty=%d)", symbol, qty)
        return resp.json()
    except requests.RequestException as e:
        logger.error("Trade failed: %s", e)
        return {"error": str(e)}


def send_email(subject, body):
    if not SMTP_EMAIL or not SMTP_PASSWORD or not RECIPIENT_EMAIL:
        logger.warning("Email not configured, skipping notification")
        return
    try:
        msg = MIMEMultipart()
        msg["From"] = SMTP_EMAIL
        msg["To"] = RECIPIENT_EMAIL
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(SMTP_EMAIL, SMTP_PASSWORD)
            server.sendmail(SMTP_EMAIL, RECIPIENT_EMAIL, msg.as_string())
        logger.info("Email sent: %s", subject)
    except Exception as e:
        logger.error("Email send failed: %s", e)


def send_webhooks(text):
    if SLACK_URL:
        try:
            requests.post(SLACK_URL, json={"text": text}, timeout=5)
        except requests.RequestException as e:
            logger.error("Slack webhook failed: %s", e)
    if DISCORD_URL:
        try:
            requests.post(DISCORD_URL, json={"content": text}, timeout=5)
        except requests.RequestException as e:
            logger.error("Discord webhook failed: %s", e)
    if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        try:
            requests.get(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                params={"chat_id": TELEGRAM_CHAT_ID, "text": text},
                timeout=5,
            )
        except requests.RequestException as e:
            logger.error("Telegram webhook failed: %s", e)


def execute_strategy():
    d = run_random_forest(df.copy()) if strategy == "RandomForest" else run_markov_chain(df.copy())
    if show_chart:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.index, y=d["Close"], name="Close"))
        buys = d[d["BuySignal"] == 1]
        fig.add_trace(
            go.Scatter(
                x=buys.index,
                y=buys["Close"],
                mode="markers",
                marker=dict(color="green", size=8),
                name="Buy",
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    return d


def gpt_summary(symbol):
    try:
        import openai

        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            return "OpenAI API key not configured."
        openai.api_key = key
        txt = f"Summarize the recent market trend for {symbol} in 50 words."
        res = openai.ChatCompletion.create(
            model="gpt-3.5-turbo", messages=[{"role": "user", "content": txt}]
        )
        return res.choices[0].message.content
    except Exception as e:
        logger.error("LLM summary failed: %s", e)
        return f"LLM error: {e}"


if st.button("Run Now"):
    d = execute_strategy()
    st.dataframe(d.tail(5)[["Close", "BuySignal"]])
    summary = gpt_summary(stock)
    st.markdown("#### Market Summary")
    st.info(summary)

if st.button("Place Trade"):
    if st.session_state.user_tier == "Free":
        st.warning("Upgrade to Pro or Admin to trade.")
    else:
        r = place_trade(stock)
        if "error" in r:
            st.error(f"Trade failed: {r['error']}")
        else:
            st.success("Trade Placed")
            st.json(r)
            send_email("Alpaca Trade Executed", f"Trade Info:\n{r}")
            send_webhooks(f"Alpaca Trade Executed: {stock}")

if st.button("Logout"):
    st.session_state.logged_in = False
    st.rerun()
