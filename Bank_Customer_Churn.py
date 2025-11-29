import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

#Loading Data

data = pd.read_csv("Churn_Modelling.csv")
df = pd.DataFrame(data)

#Drop unwanted columns

df = df.drop(columns = ['RowNumber','CustomerId','Surname'],axis = 1)

#As there are no missing values directly skipping to Label Encoding

le = LabelEncoder()
for i in df.select_dtypes(include='object').columns:
  df[i] = le.fit_transform(df[i])

#Split

X = df.iloc[:,:-1]
Y = df.iloc[:,-1]

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size= 0.3)

#Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#Training

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train,Y_train)

#Streamlit UI

st.title("🏦 Bank Customer Churn Prediction")
st.write("Enter customer details to predict if they will churn.")

# User Inputs
geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
gender = st.selectbox("Gender", ["Male", "Female"])

creditScore = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
age = st.number_input("Age", min_value=18, max_value=100, value=40)
tenure = st.number_input("Tenure (Years)", min_value=0, max_value=10, value=5)
balance = st.number_input("Balance", min_value=0.0, value=60000.0)
num_of_products = st.selectbox("Number of Products", [1, 2, 3, 4])
has_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
is_active = st.selectbox("Is Active Member?", ["Yes", "No"])
salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

# Encode text inputs just like training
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

# Predict
if st.button("Predict"):
    pred = model.predict(input_scaled)[0]
    if pred == 1:
        st.error("⚠️ The customer is likely to CHURN!")
    else:
        st.success("✅ The customer is NOT likely to churn.")