import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #ff3333;
        color: white;
    }
    h1, h2, h3 {
        color: #1e3d59;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load('car_price_model.pkl')

@st.cache_data
def load_data():
    return pd.read_csv('car_prediction_data.csv')

def main():
    st.title("🚗 Car Price Prediction App")
    st.markdown("Welcome to the interactive Machine Learning application to predict the selling price of used cars and explore the dataset.")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Predict Price", "Exploratory Data Analysis (EDA)"])
    
    # Load assets
    df = load_data()
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Error loading the model. Make sure 'car_price_model.pkl' exists. Error: {e}")
        model = None

    if page == "Predict Price":
        st.header("Predict Selling Price")
        st.markdown("Enter the car details below to get an estimated selling price.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Car Specifications")
            year = st.slider("Year of Purchase", min_value=2000, max_value=2024, value=2015, step=1)
            present_price = st.number_input("Present Showroom Price (in Lakhs)", min_value=0.0, value=5.0, step=0.1)
            kms_driven = st.number_input("Kilometers Driven", min_value=0, value=30000, step=1000)
            owner = st.selectbox("Number of Previous Owners", options=[0, 1, 2, 3])
            
        with col2:
            st.subheader("Car Type & Condition")
            fuel_type = st.selectbox("Fuel Type", options=["Petrol", "Diesel", "CNG"])
            seller_type = st.selectbox("Seller Type", options=["Dealer", "Individual"])
            transmission = st.selectbox("Transmission", options=["Manual", "Automatic"])
            
        if st.button("Predict Price", use_container_width=True):
            if model is not None:
                # Calculate Age
                age = 2024 - year
                
                # Prepare input data matching the pipeline expectations
                input_data = pd.DataFrame({
                    'Present_Price': [present_price],
                    'Kms_Driven': [kms_driven],
                    'Owner': [owner],
                    'Age': [age],
                    'Fuel_Type': [fuel_type],
                    'Seller_Type': [seller_type],
                    'Transmission': [transmission]
                })
                
                # Make prediction
                prediction = model.predict(input_data)[0]
                
                # Display result
                st.markdown("---")
                st.markdown(f"""
                <div class='metric-card'>
                    <h2 style='color: #888;'>Estimated Selling Price</h2>
                    <h1 style='color: #ff4b4b; font-size: 3em;'>₹ {prediction:.2f} Lakhs</h1>
                </div>
                """, unsafe_allow_html=True)
                
    elif page == "Exploratory Data Analysis (EDA)":
        st.header("Exploratory Data Analysis")
        st.markdown("Understand the relationships and distributions in the car dataset.")
        
        st.subheader("Dataset Overview")
        st.dataframe(df.head())
        
        # Display dataset statistics
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Cars", len(df))
        col2.metric("Average Selling Price", f"₹ {df['Selling_Price'].mean():.2f} L")
        col3.metric("Oldest Car Year", df['Year'].min())
        
        st.markdown("---")
        
        st.subheader("Data Visualizations")
        
        # Distribution of Selling Price
        st.markdown("#### Distribution of Selling Prices")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(df['Selling_Price'], kde=True, color='teal', ax=ax)
        ax.set_title('Selling Price Distribution')
        st.pyplot(fig)
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("#### Fuel Type vs Selling Price")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(x='Fuel_Type', y='Selling_Price', data=df, ax=ax, palette='Set2')
            st.pyplot(fig)
            
        with col_chart2:
            st.markdown("#### Transmission vs Selling Price")
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(x='Transmission', y='Selling_Price', data=df, ax=ax, palette='Set3')
            st.pyplot(fig)
            
        st.markdown("#### Selling Price vs Present Price")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.scatterplot(x='Present_Price', y='Selling_Price', hue='Fuel_Type', data=df, ax=ax, palette='viridis')
        ax.set_title('Selling Price vs Present Price (colored by Fuel Type)')
        st.pyplot(fig)
        
        st.markdown("#### Correlation Heatmap")
        # Ensure only numeric columns are correlated
        numeric_df = df.select_dtypes(include=[np.number])
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, ax=ax)
        st.pyplot(fig)

if __name__ == "__main__":
    main()
