"""Step 4 - Streamlit app for the Wellness Tourism Package purchase prediction."""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wellness Tourism Predictor", page_icon="🧘")


@st.cache_resource
def load_model():
    return joblib.load("models/best_model.joblib")


model = load_model()
st.title("🧘 Wellness Tourism Package - Purchase Predictor")
st.write("Enter customer details to estimate the likelihood they will buy the package.")

c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 100, 35)
    contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    city = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    persons = st.number_input("Number of Persons Visiting", 1, 10, 3)
    star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0])
    marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    trips = st.number_input("Number of Trips (per year)", 0, 30, 3)
    passport = st.selectbox("Has Passport", ["No", "Yes"])
with c2:
    own_car = st.selectbox("Owns Car", ["No", "Yes"])
    children = st.number_input("Children Visiting (under 5)", 0, 5, 0)
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    income = st.number_input("Monthly Income", 0, 200000, 20000, step=500)
    pitch_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    product = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    followups = st.number_input("Number of Follow-ups", 0, 10, 3)
    duration = st.number_input("Duration of Pitch (minutes)", 0, 130, 15)

if st.button("Predict"):
    row = pd.DataFrame([{
        "Age": age, "TypeofContact": contact, "CityTier": city,
        "DurationOfPitch": duration, "Occupation": occupation, "Gender": gender,
        "NumberOfPersonVisiting": persons, "NumberOfFollowups": followups,
        "ProductPitched": product, "PreferredPropertyStar": star,
        "MaritalStatus": marital, "NumberOfTrips": trips,
        "Passport": 1 if passport == "Yes" else 0,
        "PitchSatisfactionScore": pitch_score,
        "OwnCar": 1 if own_car == "Yes" else 0,
        "NumberOfChildrenVisiting": children, "Designation": designation,
        "MonthlyIncome": income,
    }])
    st.subheader("Input data")
    st.dataframe(row)
    prob = model.predict_proba(row)[0, 1]
    st.metric("Purchase probability", f"{prob:.1%}")
    if prob >= 0.5:
        st.success("Likely to purchase - prioritise this customer.")
    else:
        st.info("Unlikely to purchase at this threshold.")
