
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# ---------------------------------
# 2. LOAD SAVED MODEL
# ---------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("random_forest_model.pkl")
    features = joblib.load("feature_names.pkl")
    return model, features

try:
    model, feature_names = load_model()
except Exception as e:
    st.error(
        "Could not load the model files. "
        "Please check that random_forest_model.pkl "
        "and feature_names.pkl are in the project folder."
    )
    st.stop()

# ---------------------------------
# 3. DASHBOARD HEADER
# ---------------------------------

st.title("🏦 Bank Customer Churn Prediction")
st.subheader("Predictive Modeling and Risk Scoring")
st.write(
    "An intelligent machine learning dashboard "
    "to identify customers at risk of leaving the bank."
)

st.divider()

# ---------------------------------
# 4. SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Customer Risk Calculator",
        "Feature Importance",
        "What-if Simulator"
    ]
)

# ---------------------------------
# 5. OVERVIEW PAGE
# ---------------------------------

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "This project uses machine learning to predict "
        "bank customer churn and estimate individual "
        "customer risk scores."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Size", "10,000", "Customers")
    col2.metric("Best ROC-AUC", "87.08%", "Gradient Boosting")
    col3.metric("Selected Model", "Random Forest")

    st.divider()

    st.subheader("Model Performance")

    performance = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Balanced Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting"
        ],
        "Accuracy": [
            0.808, 0.7135, 0.770, 0.8075, 0.870
        ],
        "Precision": [
            0.5891, 0.3872, 0.4607, 0.5191, 0.7928
        ],
        "Recall": [
            0.1867, 0.7002, 0.7641, 0.7346, 0.4889
        ],
        "F1 Score": [
            0.2836, 0.4987, 0.5749, 0.6083, 0.6049
        ],
        "ROC-AUC": [
            0.7748, 0.7771, 0.8379, 0.8648, 0.8708
        ]
    })

    st.dataframe(
        performance,
        use_container_width=True
    )

    st.info(
        "Random Forest is used for customer-level risk "
        "prediction. Gradient Boosting achieved the "
        "highest ROC-AUC in model evaluation."
    )

# ---------------------------------
# 6. CUSTOMER INPUT FUNCTION
# ---------------------------------

def customer_input():

    col1, col2 = st.columns(2)

    with col1:

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=650
        )

        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=35
        )

        tenure = st.number_input(
            "Tenure (Years)",
            min_value=0,
            max_value=10,
            value=5
        )

    with col2:

        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            max_value=250000.0,
            value=75000.0,
            step=1000.0
        )

        products = st.selectbox(
            "Number of Products",
            [1, 2, 3, 4]
        )

        credit_card = st.selectbox(
            "Has Credit Card?",
            ["Yes", "No"]
        )

        active_member = st.selectbox(
            "Is Active Member?",
            ["Yes", "No"]
        )

        salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            max_value=200000.0,
            value=100000.0,
            step=1000.0
        )

    # Create model input
    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": 1 if credit_card == "Yes" else 0,
        "IsActiveMember": 1 if active_member == "Yes" else 0,
        "EstimatedSalary": salary,
        "Geography_Germany": 1 if geography == "Germany" else 0,
        "Geography_Spain": 1 if geography == "Spain" else 0,
        "Gender_Male": 1 if gender == "Male" else 0
    }])

    return customer[feature_names]


# ---------------------------------
# 7. CUSTOMER RISK CALCULATOR
# ---------------------------------

if page == "Customer Risk Calculator":

    st.header("Customer Churn Risk Calculator")

    st.write(
        "Enter customer details to estimate "
        "the probability of customer churn."
    )

    with st.form("customer_form"):

        customer = customer_input()

        submitted = st.form_submit_button(
            "Predict Customer Risk"
        )

    if submitted:

        probability = model.predict_proba(customer)[0][1]

        risk_score = probability * 100

        if risk_score >= 70:
            category = "High Risk"
            st.error("⚠️ High Churn Risk")

        elif risk_score >= 40:
            category = "Medium Risk"
            st.warning("⚠️ Medium Churn Risk")

        else:
            category = "Low Risk"
            st.success("✅ Low Churn Risk")

        st.metric(
            "Customer Churn Probability",
            f"{risk_score:.2f}%"
        )

        st.progress(float(probability))

        st.write("Risk Category:", category)

        if category == "High Risk":
            st.write(
                "Suggested action: Prioritize personalized "
                "retention outreach and investigate customer needs."
            )

        elif category == "Medium Risk":
            st.write(
                "Suggested action: Monitor customer activity "
                "and consider targeted engagement."
            )

        else:
            st.write(
                "Suggested action: Maintain regular engagement "
                "and monitor customer satisfaction."
            )

# ---------------------------------
# 8. FEATURE IMPORTANCE PAGE
# ---------------------------------

if page == "Feature Importance":

    st.header("Customer Churn Feature Importance")

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    st.dataframe(
        importance,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        importance["Feature"],
        importance["Importance"]
    )

    ax.set_xlabel("Importance Score")
    ax.set_title("Random Forest Feature Importance")
    ax.invert_yaxis()

    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------
# 9. WHAT-IF SIMULATOR
# ---------------------------------

if page == "What-if Simulator":

    st.header("Customer What-if Simulator")

    st.write(
        "Change customer details and observe how "
        "the predicted churn probability changes."
    )

    customer = customer_input()

    probability = model.predict_proba(customer)[0][1]

    st.divider()

    st.subheader("Simulated Customer Risk")

    st.metric(
        "Predicted Churn Probability",
        f"{probability * 100:.2f}%"
    )

    if probability >= 0.70:
        st.error("High Risk Customer")

    elif probability >= 0.40:
        st.warning("Medium Risk Customer")

    else:
        st.success("Low Risk Customer")

# ---------------------------------
# 10. FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Bank Customer Churn Prediction | "
    "Machine Learning Internship Project"
)
