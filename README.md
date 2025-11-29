# Bank Customer Churn Prediction

A simple Machine Learning + Streamlit project that predicts whether a bank customer will churn based on demographic and financial details.

---

## Dataset Used
This project uses the **Bank Customer Churn Modelling** dataset from Kaggle. 
This data set contains details of a bank's customers and the target variable is a binary variable reflecting the fact whether the customer left the bank (closed his account) or he continues to be a customer.

It contains **10,000 customer records** from a European bank.

The goal is to predict **churn** — whether a customer **left the bank** (`Exited = 1`) or **continues as a customer** (`Exited = 0`).

The dataset includes:
- Demographics: Geography, Gender, Age  
- Bank relationship: Tenure, Number of Products, Active Member  
- Financial details: Credit Score, Balance, Estimated Salary  

The following non-useful identifiers were removed:
- RowNumber  
- CustomerId  
- Surname  

---

##  Tools & Libraries
- Python  
- Pandas, NumPy  
- Scikit-Learn  
- Streamlit  

---

## How to Run
```bash
streamlit run Bank_Customer_Churn.py
