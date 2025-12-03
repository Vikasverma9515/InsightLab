# 🔬 InsightLab: No-Code ML Studio

## 📖 Project Overview
**InsightLab** is a powerful, web-based platform designed to democratize Machine Learning. It allows users to upload raw CSV datasets, automatically preprocess them using advanced techniques, train sophisticated ML models, and make predictions—**all without writing a single line of code.**

This project bridges the gap between complex data science workflows and non-technical users, providing a premium, intuitive interface for end-to-end model development.

---

## 🚀 Key Features

### 1. 📂 Intelligent Data Ingestion
*   **Drag & Drop Interface:** Seamlessly upload CSV files up to 10MB.
*   **Auto-Detection:** Automatically identifies numerical and categorical columns.
*   **Instant Preview:** View the first 5 rows of your raw data immediately.

### 2. 🔧 Advanced Automated Preprocessing
The system handles the "dirty work" of data science automatically:
*   **Missing Value Imputation:**
    *   *Numerical:* Fills missing values with the **Median** (robust to outliers).
    *   *Categorical:* Fills missing values with the **Mode** (most frequent value).
*   **Outlier Handling:** Detects and caps outliers using the **IQR (Interquartile Range)** method.
*   **Feature Engineering:** Automatically creates new features (e.g., `BMI_Category`, `Age_Group` for medical data) to improve model performance.
*   **Categorical Encoding:** Converts text labels to numbers using **One-Hot Encoding**.
*   **Class Balancing:** Automatically handles imbalanced datasets using **Random Oversampling**.
*   **Scaling:** Standardizes features internally for optimal model convergence.

### 3. 🧠 Robust Model Training
Supports a variety of industry-standard algorithms:
*   **🌲 Random Forest:** Best for general-purpose accuracy and robustness.
*   **⚡ XGBoost:** High-performance gradient boosting for competitive results.
*   **📊 Logistic Regression:** Great for baseline classification tasks.
*   **🎯 Support Vector Machine (SVM):** Effective for complex, high-dimensional data.

### 4. 📊 Comprehensive Evaluation
*   **Performance Metrics:** Real-time calculation of Accuracy, Precision, Recall, and F1-Score.
*   **Interactive Visualizations:**
    *   *Confusion Matrix:* To visualize prediction errors.
    *   *ROC Curve:* To assess classifier performance.
    *   *Feature Importance:* To understand which factors drive predictions.

### 5. 🔮 Real-Time Predictions
*   **Dynamic Form Generation:** Automatically creates a prediction form based on the trained model's features.
*   **Instant Results:** Get immediate predictions with probability scores.

---

## 🛠️ Technical Architecture

### **Frontend (The Interface)**
*   **HTML5 & CSS3:** Custom-built "Premium Dark Mode" UI with glassmorphism effects.
*   **JavaScript (Vanilla):** Handles asynchronous API calls, DOM manipulation, and dynamic updates.
*   **Chart.js:** Renders interactive, responsive charts for model metrics.

### **Backend (The Engine)**
*   **Python & Flask:** A lightweight, robust web server handling API requests.
*   **Scikit-Learn:** The core library for preprocessing, model training, and metrics.
*   **Pandas & NumPy:** High-performance data manipulation and numerical analysis.
*   **XGBoost:** Integrated for advanced gradient boosting capabilities.

---

## ⚙️ How It Works (Workflow)

1.  **Upload:** User uploads a CSV (e.g., `diabetes.csv`).
2.  **Preprocess:**
    *   Backend analyzes data types.
    *   Cleans missing values and outliers.
    *   Encodes and scales features.
    *   Returns a detailed "Preprocessing Report" to the UI.
3.  **Train:**
    *   User selects the Target Column (what to predict).
    *   User chooses an Algorithm (e.g., Random Forest).
    *   Backend splits data (80% train / 20% test) and trains the model.
4.  **Evaluate:** System returns accuracy scores and generates performance charts.
5.  **Predict:** User enters new data points to get a real-time prediction (e.g., "Diabetic" or "Not Diabetic").

---

## 💻 Setup & Installation

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Application:**
    ```bash
    python app.py
    ```

3.  **Access the App:**
    Open your browser and navigate to: `http://localhost:5001`

---

## 🧪 Lab Evaluation Notes
*   **Robustness:** The app handles errors gracefully (e.g., wrong file type, empty columns).
*   **Scalability:** The modular design allows easy addition of new models or preprocessing steps.
*   **User Experience:** The "No-Code" approach makes ML accessible to everyone.
# InsightLab
