# Heart Disease Risk Prediction

A Streamlit app that uses a trained K-nearest neighbors model to estimate heart-disease risk from user-entered health metrics.

## Run locally

1. Install Python.
2. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Start the app:

   ```powershell
   python -m streamlit run app.py
   ```

The model, scaler, and expected feature columns are loaded from the project directory. Keep the `.pkl` files alongside `app.py`.

This project is for educational purposes only and is not a medical diagnosis or a substitute for professional medical advice.
