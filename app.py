import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

st.set_page_config(layout="wide")

st.title("Credit Card Fraud Detection System")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Data Exploration", "Model Performance", "Model Prediction"])

@st.cache_data
def load_data():
    data = pd.read_csv("creditcard.csv")
    return data

data = load_data()

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the models
lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)

rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)


if page == "Data Exploration":
    st.header("Data Exploration")
    st.write("### Data Summary")
    st.write(data.describe())

    st.write("### Transaction Amount Distribution")
    fig_hist = px.histogram(data, x="Amount", nbins=50, title="Distribution of Transaction Amount")
    st.plotly_chart(fig_hist)

    st.write("### V1 vs V2 Scatter Plot")
    fig_scatter = px.scatter(data, x="V1", y="V2", color="Class", title="V1 vs V2")
    st.plotly_chart(fig_scatter)

    st.write("### Sample of Fraudulent Transactions")
    st.write(data[data["Class"] == 1].head())

    st.write("### Sample of Non-Fraudulent Transactions")
    st.write(data[data["Class"] == 0].head())

elif page == "Model Performance":
    st.header("Model Performance")

    model_choice = st.radio("Choose a model to evaluate", ("Logistic Regression", "Random Forest"))

    if model_choice == "Logistic Regression":
        model = lr_model
    else:
        model = rf_model

    y_pred = model.predict(X_test)

    st.write("### Performance Metrics")
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)

    st.write(f"**Accuracy:** {accuracy:.4f}")
    st.write(f"**Precision:** {precision:.4f}")
    st.write(f"**Recall:** {recall:.4f}")

    st.write("### Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    st.write(cm)

    if model_choice == "Logistic Regression":
        st.write("### Feature Importance")
        feature_importance = pd.DataFrame({'feature': X.columns, 'importance': model.coef_[0]})
        feature_importance = feature_importance.sort_values('importance', ascending=False)

        fig_importance = px.bar(feature_importance, x='feature', y='importance', title='Feature Importance')
        st.plotly_chart(fig_importance)
    else:
        st.write("### Feature Importance")
        feature_importance = pd.DataFrame({'feature': X.columns, 'importance': model.feature_importances_})
        feature_importance = feature_importance.sort_values('importance', ascending=False)

        fig_importance = px.bar(feature_importance, x='feature', y='importance', title='Feature Importance')
        st.plotly_chart(fig_importance)


elif page == "Model Prediction":
    st.header("Model Prediction")
    st.write("Enter the transaction details to predict if it's fraudulent or not.")

    model_choice = st.radio("Choose a model for prediction", ("Logistic Regression", "Random Forest"))

    if model_choice == "Logistic Regression":
        model = lr_model
    else:
        model = rf_model

    with st.form("prediction_form"):
        time = st.number_input("Time", value=0)
        v1 = st.number_input("V1", value=0.0)
        v2 = st.number_input("V2", value=0.0)
        v3 = st.number_input("V3", value=0.0)
        v4 = st.number_input("V4", value=0.0)
        v5 = st.number_input("V5", value=0.0)
        amount = st.number_input("Amount", value=0.0)

        submit_button = st.form_submit_button(label="Predict")

    if submit_button:
        features = [[time, v1, v2, v3, v4, v5, amount]]
        prediction = model.predict(features)

        if prediction[0] == 1:
            st.error("This transaction is likely fraudulent.")
        else:
            st.success("This transaction is likely not fraudulent.")
