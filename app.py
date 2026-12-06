import streamlit as st 
import pandas as pd 
import numpy as np 
import joblib 

random_forest_classifier = joblib.load("random_forest.pkl")
gradient_boosting_classifier = joblib.load("gradient_boosting.pkl")
extra_trees_classifier = joblib.load("extra_trees.pkl")
scaler = joblib.load("scaler.pkl")

st.header("\U0001F68C SG Bus Passenger Demand Predictor")
st.subheader("SINGAPORE PUBLIC TRANSPORTATION PREDICTION SYSTEM")
st.caption("Predict passenger demand levels for Singapore bus services using machine learning")


st.write("**01 - Bus service information** ")
bus_service = st.number_input("**Bus Service Number**", step = 1)
region = st.selectbox("**Region**", ["North-East", "North", "West", "East", "Central"])
bus_type = st.radio("**Bus Type**", ["Single-deck", "Double-deck", "Bendy"])


st.write("**02 - Operational information**")
day_type = st.selectbox("**Day Type**", ["Weekday", "Saturday", "Sunday/Public Holiday"])
time_period = st.selectbox("**Time Period**", ["Off-Peak", "Morning Peak", "Evening Peak", "Late Night"])
service_frequency_buses_per_hour = st.number_input("**Service Frequency Buses Per Hour**")
route_length_km = st.number_input("**Route Length (KM)**")
is_interchange_route = st.radio("**Interchange Route?**", ["Yes", "No"])
nearby_attractions_count = st.number_input("**Number of Nearby Attractions**", step = 1)


st.write("**03 - Machine Learning Model** ")
model = st.radio("**Choose ONE model**", ["Random Forest Classifier", 
                                          "Gradient Boosting Classifier", 
                                          "Extra Trees Classifier"])


if region == "North-East":
    region = 0 
elif region == "North":
    region = 1
elif region == "West":
    region = 2 
elif region == "East":
    region = 3
elif region == "Central":
    region = 4


if bus_type == "Single-deck":
    bus_type = 0 
elif bus_type == "Double-deck":
    bus_type = 1 
elif bus_type == "Bendy":
    bus_type = 2
    

if day_type == "Weekday":
    day_type = 0 
elif day_type == "Saturday":
    day_type = 1 
elif day_type == "Sunday/Public Holiday":
    day_type = 2


if time_period == "Off-Peak":
    time_period = 0 
elif time_period == "Morning Peak":
    time_period = 1 
elif time_period == "Evening Peak":
    time_period = 2 
elif time_period == "Late Night":
    time_period = 3 


if is_interchange_route == "No":
    is_interchange_route = 0 
elif is_interchange_route == "Yes":
    is_interchange_route = 1 


prediction = st.button("Prediction")

if prediction:
    st.write("**04 - Prediction Result**")
    
    bus_df = pd.DataFrame({"bus_service": [bus_service], 
                           "region": [region], 
                           "bus_type": [bus_type], 
                           "day_type": [day_type], 
                           "time_period": [time_period], 
                           "service_frequency_buses_per_hour": [service_frequency_buses_per_hour], 
                           "route_length_km": [route_length_km], 
                           "is_interchange_route": [is_interchange_route], 
                           "nearby_attractions_count": [nearby_attractions_count]})
    
    bus_df[['bus_service', 'service_frequency_buses_per_hour', 'route_length_km', 'nearby_attractions_count']] = scaler.transform(bus_df[['bus_service', 'service_frequency_buses_per_hour', 'route_length_km', 'nearby_attractions_count']])
    
    if model == "Random Forest Classifier":
        bus_prediction = random_forest_classifier.predict(bus_df)
    elif model == "Gradient Boosting Classifier":
        bus_prediction = gradient_boosting_classifier.predict(bus_df)
    elif model == "Extra Trees Classifier":
        bus_prediction = extra_trees_classifier.predict(bus_df)
    
    st.metric(label = "PREDICTED PASSENGER DEMAND", value = bus_prediction[0])
    
    
        
    
    
    
    