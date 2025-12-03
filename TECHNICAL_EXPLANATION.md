# 📘 InsightLab: Technical Code Walkthrough & Data Flow

This document explains **exactly how the code works**, function by function, so you can confidently explain it during your evaluation.

---

## 🏗️ Architecture Overview
*   **Frontend (Client):** `web/index.html`, `web/styles.css`, `web/app.js`. It runs in the browser.
*   **Backend (Server):** `app.py` (Flask). It listens for requests from the frontend.
*   **ML Engine (Logic):** `ml_engine.py`. It contains the actual "Brain" (preprocessing, training, math).

---

## 🔄 Flow 1: File Upload
**Goal:** User drags & drops a CSV file, and the system saves it and shows a preview.

### 1. Frontend (`app.js`)
*   **Function:** `handleFileUpload(file)`
*   **Action:** Creates a `FormData` object containing the file and sends a `POST` request to `http://localhost:5001/api/upload`.
*   **UI Update:** When the response comes back, it calls `createPreviewTable()` to generate the HTML table for the first 5 rows.

### 2. Backend (`app.py`)
*   **Function:** `upload_file()` (Route: `/api/upload`)
*   **Logic:**
    1.  Receives the file.
    2.  Generates a unique ID (UUID) for the session.
    3.  Saves the file to the `uploads/` folder.
    4.  Reads the first 5 rows using `pandas`.
    5.  **Returns:** JSON with `filename`, `file_id`, `columns`, and `preview` data.

---

## 🔄 Flow 2: Data Preprocessing
**Goal:** Clean the data (handle missing values, outliers, etc.) before training.

### 1. Frontend (`app.js`)
*   **Event:** `preprocessBtn` click listener.
*   **Action:** Sends a `POST` request to `/api/preprocess` with the `file_id`.
*   **UI Update:** Receives a "Preprocessing Report" and dynamically builds the "Detailed Steps" list using the log returned by the server.

### 2. Backend (`app.py`)
*   **Function:** `preprocess_dataset()` (Route: `/api/preprocess`)
*   **Action:** Loads the CSV and calls `ml_engine.preprocess_and_analyze()`.

### 3. ML Engine (`ml_engine.py`)
*   **Function:** `preprocess_and_analyze(df)`
    *   **Logic:** This is the "Master" function that orchestrates the cleaning.
    *   It calls `advanced_preprocess_data()` internally to do the heavy lifting.
    *   It tracks every change (e.g., "Imputed 5 missing values") and adds it to a `steps_log`.
*   **Function:** `advanced_preprocess_data(df)`
    *   **Step 1 (Zeros):** Replaces invalid 0s (e.g., 0 Glucose) with `NaN`.
    *   **Step 2 (Outliers):** Calculates IQR (Interquartile Range). Any value outside `Q1 - 1.5*IQR` and `Q3 + 1.5*IQR` is capped.
    *   **Step 3 (Feature Engineering):** Creates new columns like `BMI_Category` or `Age_Group` if relevant columns exist.
    *   **Step 4 (Imputation):** Fills missing numbers with **Median** and text with **Mode**.
    *   **Step 5 (Encoding):** Uses `OneHotEncoder` to turn text (e.g., "Male", "Female") into numbers (0, 1).

---

## 🔄 Flow 3: Model Training
**Goal:** Train the model and show progress in real-time.

### 1. Frontend (`app.js`)
*   **Event:** `trainBtn` click listener.
*   **Action:** Opens a connection to `/api/train` using `EventSource`. This allows the server to stream updates (0%... 10%... 100%) without the page reloading.
*   **UI Update:** Updates the width of the `.progress-fill` bar based on the percentage received.

### 2. Backend (`app.py`)
*   **Function:** `train_model()` (Route: `/api/train`)
*   **Logic:**
    1.  Gets the `target_column` and `model_type` from the request.
    2.  Calls `ml_engine.train_model_with_progress()`.
    3.  **Streaming:** Uses `yield` to send progress messages back to the frontend step-by-step.

### 3. ML Engine (`ml_engine.py`)
*   **Function:** `train_model_with_progress()`
    *   **Step 1:** Detects if it's a **Classification** (predicting categories) or **Regression** (predicting numbers) task using `detect_task_type()`.
    *   **Step 2:** Splits data into Training (80%) and Testing (20%) sets.
    *   **Step 3:** Balances the training data (if classification) using Random Oversampling.
    *   **Step 4:** Initializes the selected model (e.g., `RandomForestClassifier`).
    *   **Step 5:** Trains the model (`model.fit()`).
    *   **Step 6:** Evaluates the model (`model.predict()`) on the test set.
    *   **Step 7:** Calculates metrics (Accuracy, Precision, Recall, F1).
    *   **Step 8:** Saves the trained model to the `trained_model/` folder using `pickle`.

---

## 🔄 Flow 4: Prediction
**Goal:** Use the saved model to predict new outcomes.

### 1. Frontend (`app.js`)
*   **Event:** `predictBtn` click listener.
*   **Action:** Collects all the values entered in the input forms. Sends a `POST` request to `/api/predict`.
*   **UI Update:** Shows the result card with the prediction (e.g., "Diabetic") and the probability score.

### 2. Backend (`app.py`)
*   **Function:** `predict()` (Route: `/api/predict`)
*   **Logic:**
    1.  Loads the saved model and the column structure from `trained_model/`.
    2.  Creates a DataFrame from the user's input.
    3.  Ensures the input columns match exactly what the model expects (adding missing columns as 0 if necessary).
    4.  Calls `model.predict()`.
    5.  **Returns:** The result string.

---

## 📝 Summary for Explanation
If asked **"How does the data move?"**:
> "The Frontend collects the file/input and sends it to the Flask Backend via API calls. The Backend uses the ML Engine to process the data using Pandas and Scikit-Learn, then sends the results back as JSON, which the Frontend displays using JavaScript."

If asked **"Where is the ML logic?"**:
> "All the ML logic is in `ml_engine.py`. That's where we handle missing values, outliers, encoding, and the actual model training."
