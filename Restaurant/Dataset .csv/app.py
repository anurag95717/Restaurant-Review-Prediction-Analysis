import streamlit as st
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
st.set_page_config(layout="wide")
scaler = joblib.load("Scaler.pkl")
st.title("Restaurant Rating Prediction App")

st.caption("This app helps you to predict a restaurants review class")
st.divider()
averagecost = st.number_input("Please enter the estimated average cost for two ", min_value=50,max_value=9999999,value=1000, step=200)
tablebooking = st.selectbox("Restaurant has table booking?",["yes","No"])

onlinedelivery = st.selectbox('Restaurant has online booking?',["yes","No"])
pricerange = st.selectbox("What is the price range (1 Cheapest, 4 Most Expensive)",[1,2,3,4])

predictbutton = st.button("Predict the review!")

st.divider()
model = joblib.load("mlmodel.pkl")

bookingstatus = 1 if tablebooking == "yes" else 0

deliveryststus = 1 if onlinedelivery == "yes" else 0

# Has table booking 0 is no 1 is yes
#Has online delivery 0 is no 1 is yes
values = [[averagecost,bookingstatus,deliveryststus,pricerange]]
my_x_values = np.array(values)
x = scaler.transform(my_x_values)


if predictbutton :
    st.show()
    prediction = model.predict(x)
    st.write(prediction)

    #Above 2 below 2.5 Poor
    #Above 2.5 below 3.5 Average
    #Above 3.5 below 4.0 Good
    #Above 4.0 below 4.5 very Good
    #Above 4.5 Excellent

    if prediction <2.5:
        st.write("Poor")
    elif prediction <3.5:
        st.write ("Average")
    elif prediction < 4.0:
        st.write("Good")
    elif prediction <4.5:
        st.write("Very Good")
    else:
        st.write("Excellent")