import streamlit as st # type: ignore
import requests # type: ignore

# 1. Page Configuration
st.set_page_config(page_title="CLV Predictor", page_icon="💰", layout="centered")

# 2. Header and Styling
st.title("💰 Customer Value Predictor")
st.markdown("""
This tool uses a **Random Forest** model to predict the total value a customer will bring to your business. 
Fill in the details below to see the prediction.
""")
st.divider()

# 3. Create input fields in two clean columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Purchase Habits")
    avg_order = st.number_input("Average Order Value ($)", min_value=0.0, value=100.0, step=10.0)
    freq = st.number_input("Total Lifetime Frequency", min_value=0.0, value=5.0, step=1.0)
    monthly_freq = st.number_input("Orders Per Month", min_value=0.0, value=1.0, step=0.1)

with col2:
    st.subheader("Customer History")
    recency = st.number_input("Days Since Last Purchase", min_value=0.0, value=10.0, step=1.0)
    tenure = st.number_input("Total Days as a Customer", min_value=0.0, value=100.0, step=10.0)
    daily_val = st.number_input("Average Daily Value", min_value=0.0, value=2.0, step=0.5)

st.divider()

# 4. The Prediction Logic
if st.button("Calculate Predicted CLV", type="primary", use_container_width=True):
    # This must match the CustomerData class in main.py exactly!
    payload = {
        "MonthlyFrequency": monthly_freq,
        "Recency_days": recency,
        "Tenure_days": tenure,
        "DailyValue": daily_val,
        "Frequency": freq,
        "AvgOrderValue": avg_order
    }
    
    try:
        # Send the data to your FastAPI 'Brain'
        response = requests.post("http://127.0.0.1:8000/predict", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            
            # Check if the 'Brain' sent back the success status and the prediction
            if result.get("status") == "success":
                prediction = result["Predicted_CLV"]
                
                # Display the Result Beautifully
                st.balloons()
                st.success(f"### 🎯 The Predicted CLV is: ${prediction:,.2f}")
                
                # Add a small insight based on the result
                if prediction > 1000:
                    st.info("💎 **Insight:** This is a High-Value customer!")
                else:
                    st.info("✅ **Insight:** This is a Standard-Value customer.")
            else:
                st.error(f"⚠️ The Brain encountered an error: {result.get('message')}")
        else:
            st.error(f"🚫 Cannot connect to the Brain! (Status Code: {response.status_code})")
            st.warning("Make sure your terminal running 'main.py' is active.")
            
    except Exception as e:
        st.error(f"🔌 Connection Error: Could not reach the API. Is 'main.py' running?")