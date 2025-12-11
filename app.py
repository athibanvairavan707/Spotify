import streamlit as st
import pandas as pd
import joblib
import json
import os

st.set_page_config(page_title='Spotify Churn Prediction', layout='centered')
st.title('🎶 Spotify Churn Prediction')

MODEL_FILE = 'rf_model.pkl'
FEATURE_FILE = 'feature_columns.json'

# Load model
model = joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None
if model:
    st.success('✅ Model loaded successfully')
else:
    st.error('❌ Model file not found. Please ensure rf_model.pkl is in the same directory.')

# Load feature list
feature_cols = json.load(open(FEATURE_FILE)) if os.path.exists(FEATURE_FILE) else None
if not feature_cols:
    st.error('❌ Feature list (feature_columns.json) not found.')

# Input section
st.header('Enter User Details for Churn Prediction')

# Numerical Inputs
col1, col2 = st.columns(2)
with col1:
    age = st.slider('Age', 16, 80, 25)
    listening_time = st.number_input('Listening Time (minutes/week)', min_value=0, max_value=500, value=150)
    songs_played_per_day = st.number_input('Songs Played Per Day', min_value=0, max_value=200, value=50)
    skip_rate = st.slider('Skip Rate (0.0 - 1.0)', 0.0, 1.0, 0.25, 0.01)

with col2:
    ads_listened_per_week = st.number_input('Ads Listened Per Week', min_value=0, max_value=50, value=5)
    offline_listening_bool = st.checkbox('Offline Listening Enabled', value=True)
    offline_listening = 1 if offline_listening_bool else 0

    gender = st.selectbox('Gender', ['Female', 'Male', 'Other'], index=0)
    country = st.selectbox('Country', ['AU', 'CA', 'DE', 'FR', 'IN', 'PK', 'UK', 'US'], index=0)

# Categorical Inputs (continued in a new row for better layout)
col3, col4 = st.columns(2)
with col3:
    subscription_type = st.selectbox('Subscription Type', ['Family', 'Free', 'Premium', 'Student'], index=0)
with col4:
    device_type = st.selectbox('Device Type', ['Desktop', 'Mobile', 'Web'], index=0)


# Prepare input data for prediction
input_data = {
    'age': age,
    'listening_time': listening_time,
    'songs_played_per_day': songs_played_per_day,
    'skip_rate': skip_rate,
    'ads_listened_per_week': ads_listened_per_week,
    'offline_listening': offline_listening,
}

# Add one-hot encoded categorical features
# Base values for drop_first=True based on pd.get_dummies behavior:
# gender: 'Female' is the base. Columns: gender_Male, gender_Other
input_data['gender_Male'] = 1 if gender == 'Male' else 0
input_data['gender_Other'] = 1 if gender == 'Other' else 0

# country: 'AU' is the base. Columns: country_CA, country_DE, country_FR, country_IN, country_PK, country_UK, country_US
country_mapping = {
    'CA': 'country_CA', 'DE': 'country_DE', 'FR': 'country_FR',
    'IN': 'country_IN', 'PK': 'country_PK', 'UK': 'country_UK', 'US': 'country_US'
}
for k, v in country_mapping.items():
    input_data[v] = 1 if country == k else 0

# subscription_type: 'Family' is the base. Columns: subscription_type_Free, subscription_type_Premium, subscription_type_Student
subscription_mapping = {
    'Free': 'subscription_type_Free', 'Premium': 'subscription_type_Premium', 'Student': 'subscription_type_Student'
}
for k, v in subscription_mapping.items():
    input_data[v] = 1 if subscription_type == k else 0

# device_type: 'Desktop' is the base. Columns: device_type_Mobile, device_type_Web
device_mapping = {
    'Mobile': 'device_type_Mobile', 'Web': 'device_type_Web'
}
for k, v in device_mapping.items():
    input_data[v] = 1 if device_type == k else 0


input_df = pd.DataFrame([input_data])


st.subheader('Input Preview')
st.dataframe(input_df)

if st.button('🔍 Predict Churn'):
    if model is None or feature_cols is None:
        st.error('Model or feature list not loaded.')
    else:
        # Create a DataFrame with all expected feature columns, initialized to 0
        X_pred = pd.DataFrame(0, index=[0], columns=feature_cols)
        # Populate the DataFrame with user input values
        for col_name in input_df.columns:
            if col_name in X_pred.columns:
                X_pred[col_name] = input_df[col_name].iloc[0]

        pred = model.predict(X_pred)[0]
        prob = model.predict_proba(X_pred)[0][1] if hasattr(model, "predict_proba") else None

        if pred == 1:
            st.error(f'⚠️ High risk of churn (Probability of churn: {prob:.2f})')
        else:
            st.success(f'✅ Low risk of churn (Probability of churn: {prob:.2f})')
