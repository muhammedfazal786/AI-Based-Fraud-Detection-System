import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Based Fraud Detection System",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI Based Fraud Detection System")
st.markdown("---")

# --------------------------------------------------
# Load Model
# --------------------------------------------------

model = joblib.load("models/fraud_model_v2.pkl")
label_encoders = joblib.load("models/label_encoders.pkl")

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("Project Details")

st.sidebar.success("Machine Learning Project")

st.sidebar.write("### Algorithm")
st.sidebar.write("Random Forest Classifier")

st.sidebar.write("### Dataset")
st.sidebar.write("Brazilian Olist E-Commerce Dataset")

st.sidebar.write("### Target")
st.sidebar.write("Fraud Prediction")

# --------------------------------------------------
# Project Performance
# --------------------------------------------------

st.header("📊 Project Performance")

col1,col2,col3 = st.columns(3)

with col1:
    st.metric("Accuracy","99.24 %")

with col2:
    st.metric("Precision","88.36 %")

with col3:
    st.metric("Recall","86.16 %")

col4,col5 = st.columns(2)

with col4:
    st.metric("F1 Score","87.24 %")

with col5:
    st.metric("ROC AUC","99.77 %")

st.markdown("---")

# --------------------------------------------------
# Transaction Details
# --------------------------------------------------

st.header("Enter Transaction Details")

col1,col2=st.columns(2)

with col1:

    payment_value=st.number_input(
        "Payment Value",
        min_value=0.0,
        value=500.0
    )

    price=st.number_input(
        "Product Price",
        min_value=0.0,
        value=450.0
    )

    freight_value=st.number_input(
        "Freight Value",
        min_value=0.0,
        value=40.0
    )

    payment_installments=st.number_input(
        "Payment Installments",
        min_value=1,
        value=1
    )

    order_hour=st.slider(
        "Order Hour",
        0,
        23,
        12
    )

    order_dayofweek=st.slider(
        "Order Day Of Week",
        0,
        6,
        2
    )

    is_weekend=st.selectbox(
        "Weekend",
        [0,1]
    )

with col2:

    product_weight_g=st.number_input(
        "Product Weight (g)",
        min_value=0.0,
        value=1000.0
    )

    product_volume=st.number_input(
        "Product Volume",
        min_value=0.0,
        value=15000.0
    )

    freight_ratio=st.number_input(
        "Freight Ratio",
        min_value=0.0,
        value=0.10
    )

    payment_type=st.selectbox(
        "Payment Type",
        list(label_encoders["payment_type"].classes_)
    )

    customer_state=st.selectbox(
        "Customer State",
        list(label_encoders["customer_state"].classes_)
    )

    seller_state=st.selectbox(
        "Seller State",
        list(label_encoders["seller_state"].classes_)
    )

st.markdown("---")

predict=st.button(
    "🔍 Predict Fraud",
    use_container_width=True
)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if predict:

    # Encode categorical variables
    payment_type_encoded = label_encoders["payment_type"].transform([payment_type])[0]
    customer_state_encoded = label_encoders["customer_state"].transform([customer_state])[0]
    seller_state_encoded = label_encoders["seller_state"].transform([seller_state])[0]

    # Create dataframe
    input_data = pd.DataFrame({

        "payment_value":[payment_value],
        "price":[price],
        "freight_value":[freight_value],
        "payment_installments":[payment_installments],
        "order_hour":[order_hour],
        "order_dayofweek":[order_dayofweek],
        "is_weekend":[is_weekend],
        "product_weight_g":[product_weight_g],
        "product_volume":[product_volume],
        "freight_ratio":[freight_ratio],
        "payment_type":[payment_type_encoded],
        "customer_state":[customer_state_encoded],
        "seller_state":[seller_state_encoded]

    })

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.markdown("---")

    st.header("Prediction Result")

    st.metric(
        "Fraud Probability",
        f"{probability*100:.2f}%"
    )

    if prediction == 1:

        st.error("🚨 FRAUD DETECTED")

        if probability >= 0.80:
            st.error("Risk Level : HIGH RISK 🔴")

        elif probability >= 0.50:
            st.warning("Risk Level : MEDIUM RISK 🟠")

        else:
            st.info("Risk Level : LOW RISK 🟡")

        st.subheader("Recommendation")

        st.write("✔ Hold Payment")
        st.write("✔ Manual Verification")
        st.write("✔ Verify Customer Identity")
        st.write("✔ Check Seller Information")

    else:

        st.success("✅ NORMAL TRANSACTION")

        st.success("Risk Level : LOW")

        st.write("Transaction appears safe.")

    st.markdown("---")

    st.header("Feature Importance")

    importance = pd.DataFrame({

        "Feature":[
            "payment_value",
            "price",
            "freight_value",
            "payment_installments",
            "order_hour",
            "order_dayofweek",
            "is_weekend",
            "product_weight_g",
            "product_volume",
            "freight_ratio",
            "payment_type",
            "customer_state",
            "seller_state"
        ],

        "Importance":model.feature_importances_

    })

    importance = importance.sort_values(
        by="Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(8,6))

    ax.barh(
        importance["Feature"],
        importance["Importance"]
    )

    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance")

    st.pyplot(fig)

    st.markdown("---")

    st.success("Model Ready for Deployment ✅")