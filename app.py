
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Industrial AI | Predictive Maintenance",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Industrial AI - Predictive Maintenance")

st.markdown(
    "Machine Failure Prediction | Anomaly Detection | Explainable AI"
)

st.divider()


# ==========================================
# 2. LOAD DATA AND MODELS
# ==========================================

@st.cache_resource
def load_models():

    rf = joblib.load("random_forest_model.pkl")
    xgb = joblib.load("xgboost_model.pkl")
    anomaly = joblib.load("isolation_forest_model.pkl")
    features = joblib.load("model_features.pkl")

    return rf, xgb, anomaly, features


@st.cache_data
def load_data():

    data = pd.read_csv("data/processed_data.csv")
    anomalies = pd.read_csv("data/anomaly_results.csv")

    return data, anomalies


try:

    rf_model, xgb_model, anomaly_model, feature_names = load_models()

    df, anomaly_df = load_data()

except Exception as e:

    st.error(f"Unable to load project files: {e}")
    st.stop()


# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏭 Industrial AI")

st.sidebar.caption("Predictive Maintenance Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Machine Failure Prediction",
        "Anomaly Detection",
        "Model Performance",
        "Explainable AI"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Powered by Python, Scikit-learn, XGBoost and Streamlit")


# ==========================================
# 4. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.header("System Overview")

    total_records = len(df)

    total_failures = int(df["Machine failure"].sum())

    normal_records = total_records - total_failures

    failure_rate = total_failures / total_records * 100

    anomaly_count = int(
        (anomaly_df["Anomaly Label"] == "Anomaly").sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Failure Records", total_failures)
    col3.metric("Normal Records", normal_records)
    col4.metric("Failure Rate", f"{failure_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Machine Failure Distribution")

        failure_data = pd.DataFrame({
            "Status": ["Normal", "Failure"],
            "Count": [normal_records, total_failures]
        })

        fig = px.pie(
            failure_data,
            names="Status",
            values="Count",
            hole=0.45,
            title="Normal vs Failure Records"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Anomaly Distribution")

        anomaly_data = anomaly_df[
            "Anomaly Label"
        ].value_counts().reset_index()

        anomaly_data.columns = ["Status", "Count"]

        fig = px.pie(
            anomaly_data,
            names="Status",
            values="Count",
            hole=0.45,
            title="Normal vs Anomalous Records"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.caption(
        "Dataset: UCI AI4I 2020 Predictive Maintenance Dataset. "
        "These are benchmark records, not live machine readings."
    )


# ==========================================
# 5. MACHINE FAILURE PREDICTION
# ==========================================

elif page == "Machine Failure Prediction":

    st.header("Machine Failure Prediction")

    st.write(
        "Enter machine operating measurements to estimate "
        "the probability of machine failure."
    )

    col1, col2 = st.columns(2)

    with col1:

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )

        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=290.0,
            max_value=310.0,
            value=300.0,
            step=0.1
        )

        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=300.0,
            max_value=320.0,
            value=310.0,
            step=0.1
        )

    with col2:

        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=1000,
            max_value=3000,
            value=1500
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=3.0,
            max_value=80.0,
            value=40.0,
            step=0.1
        )

        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=100
        )

    if st.button("Predict Machine Failure", type="primary"):

        # Calculate engineered features

        temperature_difference = process_temp - air_temp

        mechanical_power = (
            torque * rotational_speed * 2 * np.pi / 60 / 1000
        )

        # Determine tool wear category

        if tool_wear <= 100:
            wear_category = "Low"

        elif tool_wear <= 200:
            wear_category = "Medium"

        else:
            wear_category = "High"

        # IMPORTANT:
        # Use exactly the same dummy columns created during training.
        # Training dropped the first alphabetical category:
        # H for Type and High for Tool Wear Category.

        input_data = pd.DataFrame([{

            "Air temperature [K]": air_temp,

            "Process temperature [K]": process_temp,

            "Rotational speed [rpm]": rotational_speed,

            "Torque [Nm]": torque,

            "Tool wear [min]": tool_wear,

            "Temperature Difference [K]": temperature_difference,

            "Mechanical Power [kW]": mechanical_power,

            "Tool Wear Category_Low": int(wear_category == "Low"),

            "Tool Wear Category_Medium": int(wear_category == "Medium"),

            "Type_L": int(machine_type == "L"),

            "Type_M": int(machine_type == "M")

        }])

        # Match model training feature names and order

        input_data = input_data.reindex(
            columns=feature_names,
            fill_value=0
        )

        # Make prediction using Random Forest

        probability = rf_model.predict_proba(input_data)[0][1]

        prediction = rf_model.predict(input_data)[0]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Estimated Failure Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Predicted Class",
                "Failure" if prediction == 1 else "Normal"
            )

        st.progress(float(probability))

        if prediction == 1:

            st.error(
                "⚠️ The model predicts a machine failure."
            )

        else:

            st.success(
                "✅ The model predicts no machine failure."
            )

        st.write("### Input Measurements")

        st.dataframe(
            input_data,
            use_container_width=True
        )

        st.caption(
            "This is a model estimate, not a guarantee of actual "
            "machine condition. The model was trained on synthetic "
            "benchmark data. Predictions outside its training "
            "distribution may be unreliable."
        )


# ==========================================
# 6. ANOMALY DETECTION
# ==========================================

elif page == "Anomaly Detection":

    st.header("Anomaly Detection")

    st.write(
        "Explore unusual operating patterns identified "
        "by the Isolation Forest algorithm."
    )

    anomaly_count = int(
        (anomaly_df["Anomaly Label"] == "Anomaly").sum()
    )

    normal_count = int(
        (anomaly_df["Anomaly Label"] == "Normal").sum()
    )

    col1, col2 = st.columns(2)

    col1.metric("Anomalies Detected", anomaly_count)

    col2.metric("Normal Observations", normal_count)

    st.divider()

    fig = px.histogram(
        anomaly_df,
        x="Anomaly Score",
        color="Anomaly Label",
        nbins=40,
        title="Distribution of Anomaly Scores",
        labels={
            "Anomaly Score": "Anomaly Score",
            "count": "Number of Records"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detected Anomalies")

    selected_anomalies = anomaly_df[
        anomaly_df["Anomaly Label"] == "Anomaly"
    ]

    st.dataframe(
        selected_anomalies.head(50),
        use_container_width=True
    )

    st.caption(
        "An anomaly indicates unusual operating measurements. "
        "It does not necessarily indicate an actual machine failure."
    )


# ==========================================
# 7. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    if os.path.exists("model_comparison.csv"):

        results = pd.read_csv("model_comparison.csv")

        st.subheader("Model Comparison")

        st.dataframe(
            results.round(4),
            use_container_width=True
        )

        metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        fig = px.bar(
            results,
            x="Model",
            y=metrics,
            barmode="group",
            title="Model Performance Comparison",
            range_y=[0, 1]
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("ROC-AUC and PR-AUC")

        auc_data = results[
            ["Model", "ROC-AUC", "PR-AUC"]
        ].melt(
            id_vars="Model",
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            auc_data,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1]
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.warning("Model comparison file not found.")


# ==========================================
# 8. EXPLAINABLE AI
# ==========================================

elif page == "Explainable AI":

    st.header("Explainable AI - SHAP")

    st.write(
        "Understand which machine measurements influence "
        "the Random Forest model's predictions."
    )

    if os.path.exists("shap_summary.png"):

        st.subheader("SHAP Summary Plot")

        st.image(
            "shap_summary.png",
            use_container_width=True
        )

    if os.path.exists("shap_feature_importance.png"):

        st.subheader("Overall Feature Importance")

        st.image(
            "shap_feature_importance.png",
            use_container_width=True
        )

    if not os.path.exists("shap_summary.png"):

        st.warning("SHAP summary graph has not been generated.")

    if not os.path.exists("shap_feature_importance.png"):

        st.warning("SHAP importance graph has not been generated.")

    st.caption(
        "SHAP explains the model's predictions. "
        "Feature importance does not establish causation."
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "Industrial AI | Predictive Maintenance & Anomaly Detection Platform"
)

st.caption(
    "Developed using Python | Pandas | Scikit-learn | "
    "XGBoost | SHAP | Streamlit"
)
