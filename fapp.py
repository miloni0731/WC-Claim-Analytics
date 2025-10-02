import streamlit as st
import joblib
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="High-Cost Claim Predictor",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="auto"
)

# --- Load Model and Feature List ---
# Use st.cache_resource to load these only once and speed up the app
@st.cache_resource
def load_model_and_features():
    """Loads the saved model and feature list."""
    try:
        model = joblib.load('final_output/best_model.pkl')
        feature_list = joblib.load('final_output/feature_list.pkl')
        return model, feature_list
    except FileNotFoundError:
        st.error("Model or feature list not found. Make sure 'best_model.pkl' and 'feature_list.pkl' are in the 'final_output' folder.")
        return None, None

model, feature_list = load_model_and_features()

# --- UI and Input Section ---
st.title("🛡️ High-Cost Claim Predictor")
st.markdown("Enter the details of a claim to predict the probability of it becoming a high-cost case.")

# We need to know the possible categories for the dropdown menus.
# In a real app, you would load these from your original dataset.
# For this example, we will hardcode some of the most common ones.
SECTOR_OPTIONS = ['Industrials', 'Health Care', 'Consumer Discretionary', 'Information Technology', 'Financials', 'Retail']
LOSS_TYPE_OPTIONS = ['Indemnity', 'Medical Only', 'Expense Only', 'Notice Only']
ACCIDENT_STATE_OPTIONS = ['CA', 'NY', 'FL', 'TX', 'PA'] # Top 5 states for example

st.header("Claim Details")

# Create columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    sector = st.selectbox("Industry Sector", options=SECTOR_OPTIONS)
    loss_type = st.selectbox("Loss Type", options=LOSS_TYPE_OPTIONS)

with col2:
    accident_state = st.selectbox("Accident State", options=ACCIDENT_STATE_OPTIONS)
    litigation = st.radio("Is the case in litigation?", ('NO', 'YES'), horizontal=True)


# --- Prediction Logic ---
if st.button("Predict Probability", type="primary"):
    if model is not None and feature_list is not None:
        # 1. Create an empty DataFrame with all the required feature columns, filled with zeros.
        input_df = pd.DataFrame(columns=feature_list)
        input_df.loc[0] = 0

        # 2. Create the one-hot encoded feature names from the user's input.
        # This is the most critical step to match the model's training format.
        input_features = {
            f"Sector/Industry_{sector}": 1,
            f"Loss Type_{loss_type}": 1,
            f"Accident State_{accident_state}": 1,
            f"Litigation_{litigation}": 1
        }

        # 3. Update the input DataFrame with the user's selections.
        for feature, value in input_features.items():
            if feature in input_df.columns:
                input_df[feature] = value
        
        # 4. Make the prediction
        try:
            prediction_proba = model.predict_proba(input_df)[0]
            high_cost_prob = prediction_proba[1] # Probability of class '1' (High Cost)

            # 5. Display the result
            st.subheader("Prediction Result")
            st.metric(label="Probability of a High-Cost Claim", value=f"{high_cost_prob:.2%}")

            if high_cost_prob > 0.6:
                st.warning("High Risk: This claim has a high probability of becoming a high-cost case. Prioritize for review.", icon="⚠️")
            elif high_cost_prob > 0.3:
                st.info("Moderate Risk: This claim should be monitored closely.", icon="ℹ️")
            else:
                st.success("Low Risk: This claim has a low probability of becoming a high-cost case.", icon="✅")

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")

    else:
        st.error("Model is not loaded. Cannot make a prediction.")

st.markdown("---")
st.write("Disclaimer: This tool is for demonstration purposes only and is based on a trained ML model.")