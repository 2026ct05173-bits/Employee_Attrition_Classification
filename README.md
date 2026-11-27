# Employee Attrition Classification Using Machine Learning

## 1. Problem Statement

The objective of this project is to develop and evaluate multiple machine learning classification models to predict employee attrition based on employee demographics, job characteristics, compensation, work experience, and job satisfaction factors.

The project aims to identify employees who are likely to leave an organization using historical employee data.

## 2. Dataset Description

The IBM HR Analytics Employee Attrition dataset is used for this classification project. The original dataset contains 1,470 employee records and 35 columns, including numerical and categorical features related to employee demographics, job roles, salary, work experience, and satisfaction.

**Target Variable:** Attrition

- Yes (1): Employee left the organization.
- No (0): Employee stayed with the organization.

**Dataset Characteristics:**
- Total records: 1,470
- Original columns: 35
- Predictive features: 30 after removing unnecessary columns
- Classification type: Binary classification
- Numerical and categorical features: Both

## 3. Why This Dataset Was Selected

- It contains more than 1,000 records, satisfying the assignment requirement.
- It has more than 12 features.
- It supports binary classification.
- It contains both numerical and categorical features.
- It provides an opportunity to examine class imbalance.
- It allows the implementation and comparison of five different classification algorithms.

## 4. Dataset Source

IBM HR Analytics Employee Attrition & Performance Dataset – Kaggle.

https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset


## 5. Data Preprocessing

The following preprocessing steps were performed:

- Checked missing values and duplicate records.
- Removed unnecessary columns such as EmployeeNumber and constant columns.
- Separated independent features (X) and target variable (y).
- Converted the target variable into numerical format:
  - No = 0
  - Yes = 1
- Identified numerical and categorical features.
- Split the dataset into 80% training and 20% testing data.
- Used stratified sampling with random_state=42.
- Applied median imputation and StandardScaler to numerical features.
- Applied most frequent imputation and OneHotEncoder to categorical features.
- Used preprocessing pipelines to prevent data leakage.

## 6. Machine Learning Algorithms

The following five classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest Classifier

## 7. Model Evaluation Metrics

All five models were evaluated using the following six metrics:

- Accuracy
- Area Under the ROC Curve (AUC)
- Precision
- Recall
- F1-Score
- Matthews Correlation Coefficient (MCC)

## 8. Model Comparison Results

The performance of all five classification models was compared using the six evaluation metrics.

The actual evaluation scores will be added in the following table.

| Model | Accuracy | AUC | Precision | Recall | F1-Score | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | To be updated | To be updated | To be updated | To be updated | To be updated | To be updated |
| Decision Tree | To be updated | To be updated | To be updated | To be updated | To be updated | To be updated |
| KNN | To be updated | To be updated | To be updated | To be updated | To be updated | To be updated |
| Gaussian Naive Bayes | To be updated | To be updated | To be updated | To be updated | To be updated | To be updated |
| Random Forest | To be updated | To be updated | To be updated | To be updated | To be updated | To be updated |

## 9. Data Visualizations

The following graphs were generated:

- Accuracy comparison
- AUC comparison
- Precision comparison
- Recall comparison
- F1-Score comparison
- MCC comparison
- Confusion matrices for all five models
- ROC curve comparison

All visualization files are saved in the results folder.

## 10. Model Observations

The five classification models were compared using six evaluation metrics.

F1-Score was considered the primary metric for selecting the best model because the dataset contains an imbalance between employees who stayed and employees who left.

The best-performing model was selected based on the actual evaluation results.

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 12. Project Structure

Employee_Attrition_Classification/

- dataset/
- model/
- results/
- Employee_Attrition_Analysis.ipynb
- README.md
- requirements.txt
- test_data.csv

## 13. How to Run the Project

1. Clone the GitHub repository.
2. Install the required dependencies:

   pip install -r requirements.txt

3. Open the Jupyter Notebook.
4. Run all notebook cells in sequence.

## 14. Conclusion

This project demonstrates the implementation and comparison of five machine learning classification algorithms for predicting employee attrition.

The models were evaluated using six performance metrics, and visualizations were generated to understand their performance.

The final model selection was based on the actual evaluation results.
