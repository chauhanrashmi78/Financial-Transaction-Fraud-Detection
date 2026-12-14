
import streamlit as st
import pandas as pd
import joblib
import os
import uuid

## Page Configuration
st.set_page_config(
    page_title="PaySim Fraud Detection",
    page_icon="💳",
    layout="wide"
)

## Model Folder
MODEL_PATH = r"D:\PROJECTS\ML\Financial_Transaction_Fraud_Detection\models"

iso_path = os.path.join(MODEL_PATH, "isolation_forest.pkl")
lof_path = os.path.join(MODEL_PATH, "lof_model.pkl")


## Actual Training Features
feature_columns = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]


## Load Models
@st.cache_resource
def load_models():

    iso_pipeline = joblib.load(iso_path)
    lof_pipeline = joblib.load(lof_path)

    return iso_pipeline, lof_pipeline


## Check Model Files
if not os.path.exists(iso_path):
    st.error("Isolation Forest model not found!")
    st.stop()

if not os.path.exists(lof_path):
    st.error("LOF model not found!")
    st.stop()


## Load Models Safely
try:

    iso_pipeline, lof_pipeline = load_models()

except Exception as e:

    st.error(f"Model Loading Error: {e}")
    st.stop()


## Check Training Features
def get_features(model):

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    if hasattr(model, "named_steps"):

        preprocessing = model.named_steps.get("preprocessing")

        if preprocessing is not None and hasattr(
            preprocessing, "feature_names_in_"
        ):
            return list(preprocessing.feature_names_in_)

    return None


iso_features = get_features(iso_pipeline)
lof_features = get_features(lof_pipeline)

if iso_features is None or lof_features is None:
    st.error("Model training feature names could not be identified.")
    st.stop()

if iso_features != feature_columns or lof_features != feature_columns:
    st.error(
        f"Model features do not match the frontend.\n\n"
        f"Isolation Forest: {iso_features}\n\n"
        f"LOF: {lof_features}"
    )
    st.stop()


## Header
st.title("💳 Financial Transaction Fraud Detection")

st.write(
    "PaySim Dataset Based Anomaly Detection System"
)

st.caption(
    "Detect unusual financial transactions using Isolation Forest and LOF."
)

st.divider()


## Sidebar Navigation
st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Fraud Detection",
        "Model Comparison",
        "About Project"
    ]
)


## Dashboard
if menu == "Dashboard":

    st.header("📊 Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Detection Models", "2")
    col2.metric("Dataset", "PaySim")
    col3.metric("System Status", "Active")

    st.divider()

    st.subheader("Available Detection Models")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            "🌲 Isolation Forest\n\n"
            "Detects unusual and isolated transactions."
        )

    with col2:
        st.info(
            "📈 Local Outlier Factor\n\n"
            "Detects transactions with unusual local behaviour."
        )

    st.divider()

    st.subheader("Project Objective")

    st.write(
        """
        This project detects unusual financial transactions
        using unsupervised machine learning algorithms.

        It analyzes:

        - Transaction type
        - Transaction amount
        - Sender old balance
        - Sender new balance
        - Receiver old balance
        - Receiver new balance
        """
    )


## Fraud Detection
elif menu == "Fraud Detection":

    st.header("🔍 Transaction Fraud Detection")

    st.write(
        "Enter the financial transaction details below."
    )

    ## Automatic IDs
    transaction_id = "TXN-" + uuid.uuid4().hex[:8].upper()

    sender_id = "C" + uuid.uuid4().hex[:10].upper()

    receiver_id = "M" + uuid.uuid4().hex[:10].upper()

    ## Input Form
    with st.form("fraud_form"):

        st.subheader("Transaction Information")

        col1, col2 = st.columns(2)

        with col1:

            transaction_type = st.selectbox(
                "Transaction Type",
                [
                    "PAYMENT",
                    "TRANSFER",
                    "CASH_OUT",
                    "DEBIT",
                    "CASH_IN"
                ]
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.01,
                value=10000.0,
                step=100.0
            )

            oldbalanceOrg = st.number_input(
                "Sender Old Balance",
                min_value=0.0,
                value=20000.0,
                step=100.0
            )

        with col2:

            newbalanceOrig = st.number_input(
                "Sender New Balance",
                min_value=0.0,
                value=10000.0,
                step=100.0
            )

            oldbalanceDest = st.number_input(
                "Receiver Old Balance",
                min_value=0.0,
                value=5000.0,
                step=100.0
            )

            newbalanceDest = st.number_input(
                "Receiver New Balance",
                min_value=0.0,
                value=15000.0,
                step=100.0
            )

        submitted = st.form_submit_button(
            "Detect Fraud",
            use_container_width=True
        )

    ## Prediction
    if submitted:

        ## Prepare Input Data
        input_data = pd.DataFrame([{
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest
        }])

        input_data = input_data[feature_columns]

        ## Balance Analysis
        sender_change = oldbalanceOrg - newbalanceOrig

        receiver_change = newbalanceDest - oldbalanceDest

        ## Expected Balance Movement
        if transaction_type in ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"]:
            expected_sender_change = amount
        else:
            expected_sender_change = -amount

        sender_mismatch = (
            abs(sender_change - expected_sender_change)
            > max(1.0, amount * 0.01)
        )

        ## Receiver Balance Check
        if transaction_type == "DEBIT":
            receiver_mismatch = False
        else:
            receiver_mismatch = (
                abs(receiver_change - amount)
                > max(1.0, amount * 0.01)
            )

        ## Model Prediction
        try:

            iso_raw = iso_pipeline.predict(input_data)[0]

            lof_raw = lof_pipeline.predict(input_data)[0]

            ## Convert Model Output
            ## -1 = Anomaly
            ## 1 = Normal

            iso_result = 1 if iso_raw == -1 else 0

            lof_result = 1 if lof_raw == -1 else 0

            ## Fraud Score
            anomaly_votes = iso_result + lof_result

            fraud_score = (anomaly_votes / 2) * 100

            ## Risk Classification
            if fraud_score == 100:

                risk_level = "High Risk"

                final_result = "Suspicious Transaction"

            elif fraud_score == 50:

                risk_level = "Medium Risk"

                final_result = "Needs Manual Review"

            else:

                risk_level = "Low Risk"

                final_result = "Normal Transaction"

            ## Transaction Identification
            st.divider()

            st.subheader("🆔 Transaction Identification")

            id1, id2, id3 = st.columns(3)

            id1.metric("Transaction ID", transaction_id)

            id2.metric("Sender ID", sender_id)

            id3.metric("Receiver ID", receiver_id)

            ## Fraud Result
            st.subheader("🎯 Fraud Detection Result")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Fraud Score",
                f"{fraud_score:.0f}/100"
            )

            col2.metric(
                "Risk Level",
                risk_level
            )

            col3.metric(
                "Anomaly Votes",
                f"{anomaly_votes}/2"
            )

            if fraud_score == 100:

                st.error("🚨 Both models detected an anomaly!")

            elif fraud_score == 50:

                st.warning("⚠️ One model detected an anomaly!")

            else:

                st.success("✅ Both models detected normal behaviour.")

            st.write("**Final Result:**", final_result)

            ## Individual Model Results
            st.divider()

            st.subheader("📊 Individual Model Predictions")

            result_df = pd.DataFrame({
                "Model": [
                    "Isolation Forest",
                    "Local Outlier Factor"
                ],
                "Prediction": [
                    "Anomaly" if iso_result == 1 else "Normal",
                    "Anomaly" if lof_result == 1 else "Normal"
                ]
            })

            st.dataframe(
                result_df,
                use_container_width=True,
                hide_index=True
            )

            ## Model Agreement
            st.subheader("Model Agreement")

            st.progress(fraud_score / 100)

            st.write(
                f"{anomaly_votes} out of 2 models detected an anomaly."
            )

            ## Balance Analysis
            st.divider()

            st.subheader("💰 Balance Analysis")

            balance1, balance2 = st.columns(2)

            with balance1:

                st.write("**Sender Account**")

                st.metric(
                    "Balance Change",
                    f"{sender_change:,.2f}"
                )

                if sender_mismatch:
                    st.warning(
                        "Sender balance movement is inconsistent "
                        "with the entered transaction amount."
                    )
                else:
                    st.success("Sender balance movement is consistent.")

            with balance2:

                st.write("**Receiver Account**")

                st.metric(
                    "Balance Change",
                    f"{receiver_change:,.2f}"
                )

                if receiver_mismatch:
                    st.warning(
                        "Receiver balance movement is inconsistent "
                        "with the entered transaction amount."
                    )
                else:
                    st.success("Receiver balance movement is consistent.")

            ## Suspicious Activity Analysis
            st.divider()

            st.subheader("🔎 Suspicious Activity Analysis")

            reasons = []

            if iso_result == 1:
                reasons.append(
                    "Isolation Forest detected unusual transaction behaviour."
                )

            if lof_result == 1:
                reasons.append(
                    "LOF detected unusual local transaction behaviour."
                )

            if sender_mismatch:
                reasons.append(
                    "Sender account balance movement is inconsistent."
                )

            if receiver_mismatch:
                reasons.append(
                    "Receiver account balance movement is inconsistent."
                )

            if reasons:

                for reason in reasons:
                    st.warning("• " + reason)

                if sender_mismatch and receiver_mismatch:

                    st.error(
                        "Unusual balance movement found on both "
                        "sender and receiver sides."
                    )

                elif sender_mismatch:

                    st.warning(
                        "Suspicious balance movement found on sender side."
                    )

                elif receiver_mismatch:

                    st.warning(
                        "Suspicious balance movement found on receiver side."
                    )

                else:

                    st.info(
                        "Models detected unusual behaviour, but the "
                        "specific account side cannot be confirmed."
                    )

            else:

                st.success(
                    "No unusual model prediction or balance movement found."
                )

            ## Transaction Details
            st.divider()

            st.subheader("📋 Transaction Details")

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Fraud Score represents agreement between two anomaly "
                "detection models. It is not the actual probability of fraud. "
                "Balance checks are indicative rules, not proof of fraud."
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")


## Model Comparison
elif menu == "Model Comparison":

    st.header("📊 Model Comparison")

    comparison = pd.DataFrame({

        "Model": [
            "Isolation Forest",
            "Local Outlier Factor"
        ],

        "Technique": [
            "Isolation Based",
            "Density Based"
        ],

        "Purpose": [
            "Detects isolated observations",
            "Detects unusual local behaviour"
        ],

        "Output": [
            "Normal / Anomaly",
            "Normal / Anomaly"
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Both models work independently and their anomaly predictions "
        "are combined to calculate the Fraud Score."
    )


## About Project
elif menu == "About Project":

    st.header("ℹ️ About Project")

    st.write(
        """
        **Project Name:** Financial Transaction Fraud Detection

        **Dataset:** PaySim

        **Machine Learning Algorithms:**

        1. Isolation Forest
        2. Local Outlier Factor

        **Technology Used:**

        - Python
        - Pandas
        - Scikit-learn
        - Streamlit
        - Joblib

        **Objective:**

        To identify unusual financial transactions using
        unsupervised anomaly detection algorithms.

        **Fraud Score:**

        The score is calculated using the agreement of
        Isolation Forest and Local Outlier Factor.
        """
    )

st.divider()

st.caption(
    "Financial Transaction Fraud Detection | PaySim Dataset"
)
