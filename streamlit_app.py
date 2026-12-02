import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Churn Prediction", layout="centered")
st.title("Prédiction de churn client")
st.write(
    "Renseignez les caractéristiques du client puis cliquez sur Prédire "
    "pour interroger l'API FastAPI."
)


def check_api_status(base_url: str) -> bool:
    try:
        resp = requests.get(f"{base_url}/docs", timeout=2)
        return resp.status_code == 200
    except requests.RequestException:
        return False


with st.sidebar:
    st.header("État de l'API")
    if check_api_status(API_URL):
        st.success("API en ligne (port 8000)")
    else:
        st.error("API hors ligne (port 8000)")

with st.form("churn_form"):
    credit_score = st.number_input(
        "CreditScore", min_value=300, max_value=900, value=619, step=1
    )
    gender = st.selectbox("Gender", options=["Female", "Male"], index=0)
    age = st.number_input("Age", min_value=18, max_value=100, value=42, step=1)
    tenure = st.number_input("Tenure", min_value=0, max_value=15, value=2, step=1)
    balance = st.number_input(
        "Balance",
        min_value=0.0,
        max_value=500000.0,
        value=0.0,
        step=100.0,
        format="%.2f",
    )
    num_of_products = st.number_input(
        "NumOfProducts", min_value=1, max_value=4, value=1, step=1
    )
    has_cr_card = st.selectbox("HasCrCard", options=[1, 0], index=0)
    is_active_member = st.selectbox("IsActiveMember", options=[1, 0], index=0)
    estimated_salary = st.number_input(
        "EstimatedSalary",
        min_value=0.0,
        max_value=500000.0,
        value=101348.88,
        step=100.0,
        format="%.2f",
    )
    submitted = st.form_submit_button("Prédire")

if submitted:
    payload = {
        "CreditScore": int(credit_score),
        "Gender": gender,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_of_products),
        "HasCrCard": int(has_cr_card),
        "IsActiveMember": int(is_active_member),
        "EstimatedSalary": float(estimated_salary),
    }

    try:
        with st.spinner("Appel à l'API en cours..."):
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)

        if response.status_code == 200:
            prediction = response.json().get("prediction")
            st.metric(label="Code prédiction", value=prediction)
            if prediction == 1:
                st.warning("Résultat : Risque de churn élevé (classe 1).")
            else:
                st.success("Résultat : Client susceptible de rester (classe 0).")
        elif response.status_code == 422:
            st.error(
                "Erreur de validation des données (422) : vérifiez les champs "
                "saisis."
            )
            st.json(response.json())
        elif response.status_code == 500:
            st.error("Erreur interne de l'API (500) lors du calcul de la prédiction.")
            st.json(response.json())
        else:
            st.error(f"Réponse inattendue de l'API (code {response.status_code}).")
    except requests.ConnectionError:
        st.error(
            "API injoignable : vérifiez que le serveur FastAPI tourne sur "
            f"{API_URL}."
        )
    except requests.Timeout:
        st.error("Délai d'attente dépassé lors de l'appel à l'API.")
    except requests.RequestException:
        st.error("Erreur réseau lors de la communication avec l'API.")
