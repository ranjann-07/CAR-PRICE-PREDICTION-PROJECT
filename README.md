# Car Price Prediction Web Application 🚗

This is an end-to-end Machine Learning project to predict the selling price of used cars based on their specifications. It features a complete pipeline from Data Cleaning and Exploratory Data Analysis (EDA) to Model Training and a dynamic Web App deployment using Streamlit.

## Features
- **Data Cleaning**: Calculated the car's age and removed redundant features.
- **Exploratory Data Analysis (EDA)**: Interactive visualizations including correlation heatmaps, price distribution, and feature analysis using Seaborn and Matplotlib.
- **Machine Learning**: Trained models like Linear Regression, Random Forest, and Gradient Boosting Regressor. The **Gradient Boosting Regressor** emerged as the best model with an $R^2$ score of **0.96**.
- **Interactive Web App**: A user-friendly and aesthetically pleasing Streamlit UI allowing users to input car details and get an instant estimated selling price.

## Files
- `car_app.py`: The main Streamlit web application script containing the UI and prediction logic.
- `maincode.py`: Python script used to clean the data, train the models, and generate the model artifact (`car_price_model.pkl`).
- `car_prediction_data.csv`: The dataset used for training and EDA.
- `car_price_model.pkl`: The serialized pre-trained Gradient Boosting model pipeline.
- `requirements.txt`: List of dependencies required to run the project.

## How to Run Locally

1. **Clone the repository / Download the folder**:
   Make sure you have all the files in one directory.

2. **Install Dependencies**:
   Open a terminal and run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit App**:
   Execute the following command in your terminal:
   ```bash
   streamlit run car_app.py
   ```

4. **Open in Browser**:
   The app should automatically open in your default browser at `http://localhost:8501`.

## Deployment
This project is deployment-ready for Streamlit Community Cloud. Simply upload these files to a GitHub repository, link the repository to your Streamlit Share account, and set `car_app.py` as the main entry point!
