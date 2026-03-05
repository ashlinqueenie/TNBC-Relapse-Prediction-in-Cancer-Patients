# 🩺 Patient Outcome Prediction (Streamlit App)

A machine learning web application to predict **patient relapse outcomes** using a trained Bagging Classifier.

## 🚀 How to Run Locally

1. Clone or download this folder:
   ```bash
   git clone <repo-url>
   cd patient_outcome_app
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate     # macOS/Linux
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. (Optional) Retrain model:
   ```bash
   python model_training.py
   ```

5. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
