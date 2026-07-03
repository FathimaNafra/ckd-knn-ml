# Chronic Kidney Disease (CKD) Classification using K-Nearest Neighbors (KNN)

## Overview

This project implements a machine learning classification model using the **K-Nearest Neighbors (KNN)** algorithm to predict whether a patient has Chronic Kidney Disease (CKD) or not. The model is trained on a dataset of medical attributes and uses hyperparameter tuning to find the optimal k-value for classification.

## Project Structure

```
ckd-knn-ml/
├── chronic_kidney_disease.csv              # Original raw dataset
├── chronic_kidney_disease_cleaned.csv      # Preprocessed dataset
├── chronic_kidney_disease_full.arff        # ARFF format of original data
├── temp_cleaned.arff                       # Cleaned data in ARFF format
├── clean_data.py                           # Data preprocessing script
└── ckd_knn_final.py                        # KNN model training and evaluation
```

## Dataset

- **Source**: Chronic Kidney Disease dataset
- **Original Shape**: Raw CSV with 24 columns and medical attributes
- **Target Variable**: `class` (0 = No CKD, 1 = CKD)
- **Features**: 23 medical indicators including:
  - Age, Blood Pressure (bp), Blood Glucose Random (bgr)
  - Blood Urea (bu), Serum Creatinine (sc), Sodium (sod), Potassium (pot)
  - Hemoglobin (hemo), Packed Cell Volume (pcv), White Blood Cell Count (wbcc), Red Blood Cell Count (rbcc)
  - Specific Gravity (sg), Albumin (al), Sugar (su), Red Blood Cells (rbc), Pus Cells (pc)
  - Pus Cell Clumps (pcc), Bacteria (ba), Hypertension (htn), Diabetes Mellitus (dm)
  - Coronary Artery Disease (cad), Appetite (appet), Pedal Edema (pe), Anemia (ane)

## Workflow

### 1. Data Preprocessing (`clean_data.py`)

The data cleaning script performs:
- **Replace missing values**: Converts '?' to `pd.NA`
- **Text normalization**: Lowercase and strip whitespace from string columns
- **Type conversion**: Converts numeric columns to appropriate data types
- **Missing value imputation**:
  - Numeric columns: Fill with **mean** value
  - Categorical columns: Fill with **mode** (most common value)
- **Categorical encoding**: Uses `LabelEncoder` to convert categorical variables to numeric values
- **Output**: Saved as `chronic_kidney_disease_cleaned.csv`

### 2. Model Training & Evaluation (`ckd_knn_final.py`)

The KNN model script:
- **Loads cleaned data** from the preprocessed CSV
- **Data split**: 80% training, 20% testing
- **Feature scaling**: Uses `StandardScaler` for normalization
- **Hyperparameter tuning**: Tests k-values = [1, 3, 5, 7, 9, 11, 13, 15]
- **Model training**: Trains KNeighborsClassifier for each k-value
- **Evaluation metrics**:
  - Accuracy score for each k-value
  - Confusion matrix analysis
- **Best model selection**: Picks the k-value with highest accuracy
- **Visualizations**:
  - Line plot: Accuracy vs K-values
  - Heatmap: Confusion matrix for k=1

## How to Run

### Prerequisites
```bash
pip install pandas scikit-learn matplotlib seaborn
```

### Step 1: Clean the Data
```bash
python clean_data.py
```
This generates `chronic_kidney_disease_cleaned.csv`

### Step 2: Train and Evaluate the Model
```bash
python ckd_knn_final.py
```
This displays:
- Model accuracy for each k-value
- Confusion matrices
- Best k-value and its accuracy
- Two visualization plots

## Results

The script outputs:
- **Training set size**: 80% of data
- **Test set size**: 20% of data
- **Best k-value**: Determined by highest accuracy
- **Accuracy metrics**: For each k-value tested
- **Confusion matrix**: For detailed classification performance

## Key Features

✅ **Comprehensive data preprocessing**: Handles missing values, type conversion, and categorical encoding
✅ **Hyperparameter optimization**: Tests 8 different k-values to find the best model
✅ **Visualization**: Accuracy curves and confusion matrix heatmaps
✅ **Scalability**: Uses feature scaling for better KNN performance
✅ **Robust tie-breaking**: When multiple k-values achieve same accuracy, selects larger k for robustness

## Technologies Used

- **Python 3.x**
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning algorithms and preprocessing
- **matplotlib**: Data visualization
- **seaborn**: Statistical data visualization

## License

This project is open source and available under the MIT License.

---

**Author**: FathimaNafra  
**Created**: January 2, 2026
