import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

# ========================= CUSTOM STYLING =========================

st.set_page_config(page_title="Churn Prediction", page_icon="🏦", layout="centered")

st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(to right, #0f172a, #1e293b, #020617);
        color: white; 
    }

    section[data-testid="stSidebar"] {
        background-color: #020617;
    }

    h1 {
        text-align: center;
        color: #38bdf8;
    }

    label, .stSelectbox, .stNumberInput {
        color: white !important;
    }

    .stButton>button {
        background: #38bdf8;
        color: black;
        font-size: 16px;
        border-radius: 12px;
        padding: 10px 25px;
        width: 100%;
    }

    .stButton>button:hover {
        background: #0ea5e9;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# ========================= LOAD DATA =========================

data = pd.read_csv("Churn_Modelling.csv")
df = pd.DataFrame(data)

# Drop unwanted columns
df = df.drop(columns=['RowNumber','CustomerId','Surname'], axis=1)

# Label Encoding
le = LabelEncoder()
for i in df.select_dtypes(include='object').columns:
    df[i] = le.fit_transform(df[i])

# Split
X = df.iloc[:,:-1]
Y = df.iloc[:,-1]

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size= 0.3)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Training
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, Y_train)

# ========================= INTERFACE =========================

st.title("🏦 Bank Customer Churn Prediction")

st.markdown("""
<div style="text-align:center; font-size:18px; padding-bottom:20px;">
AI-powered system that predicts whether a bank customer is likely to leave or stay.
</div>
""", unsafe_allow_html=True)


with st.sidebar:
    st.header("📊 About Model")
    st.markdown("""
    - Algorithm : Random Forest  
    - Data : 10,000 bank customers  
    - Target : Churn / Not Churn  
    - Accuracy : ~85%  
    """)
    st.info("Fill the details 👉")


st.subheader("📥 Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    geography = st.selectbox("🌍 Geography", ["France", "Spain", "Germany"])
    gender = st.selectbox("🧑 Gender", ["Male", "Female"])
    creditScore = st.number_input("💳 Credit Score", min_value=300, max_value=900, value=600)
    age = st.number_input("🎂 Age", min_value=18, max_value=100, value=40)
    tenure = st.number_input("📅 Tenure (Years)", min_value=0, max_value=10, value=5)

with col2:
    balance = st.number_input("💰 Balance", min_value=0.0, value=60000.0)
    num_of_products = st.selectbox("📦 Number of Products", [1, 2, 3, 4])
    has_card = st.selectbox("💳 Has Credit Card?", ["Yes", "No"])
    is_active = st.selectbox("⚡ Is Active Member?", ["Yes", "No"])
    salary = st.number_input("💼 Estimated Salary", min_value=0.0, value=50000.0)

# Encoding
geo_map = {"France": 0, "Germany": 1, "Spain": 2}
gender_map = {"Female": 0, "Male": 1}
has_card_value = 1 if has_card == "Yes" else 0
is_active_value = 1 if is_active == "Yes" else 0

input_data = np.array([[ 
    creditScore,
    geo_map[geography],
    gender_map[gender],
    age,
    tenure,
    balance,
    num_of_products,
    has_card_value,
    is_active_value,
    salary
]])

# Scale input
input_scaled = scaler.transform(input_data)

st.markdown("---")

# Button
if st.button("🔍 Predict Churn"):
    with st.spinner("Analyzing customer data..."):
        pred = model.predict(input_scaled)[0]

    if pred == 1:
        st.error("⚠️ Customer is likely to CHURN!")
    else:
        st.success("✅ Customer is NOT likely to churn.")

st.markdown("---")

st.markdown("""
<div style="text-align:center; font-size:14px; color:gray;">
Built using Streamlit & Machine Learning<br>
By Ghanasyam T.D
</div>
""", unsafe_allow_html=True)
