# Employee Attrition Classification Using Machine Learning

## 1. Project Overview

This project develops and evaluates five machine learning classification
algorithms to predict employee attrition using employee demographics,
job-related information, compensation details, and work-related factors.

The target variable is **Attrition**, which indicates whether an
employee has left the organization (`Yes`) or stayed (`No`).

## 2. Problem Statement

The objective is to build classification models that can identify
employees who may leave an organization. The models are evaluated using
multiple classification metrics so their performance can be compared,
especially because the target classes are imbalanced.

## 3. Dataset Description

-   **Dataset:** IBM HR Analytics Employee Attrition dataset
-   **Source:** [Kaggle -- IBM HR Analytics Employee Attrition
    Dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
-   **Original records:** 1,470
-   **Original columns:** 35
-   **Target column:** `Attrition`
-   **Missing values:** 0
-   **Duplicate records:** 0
-   **Target distribution:**
    -   `No`: 1,233 (83.88%)
    -   `Yes`: 237 (16.12%)

The dataset contains numerical and categorical employee attributes.

## 4. Data Preprocessing

The following preprocessing steps were performed:

1.  Checked the dataset for missing values and duplicate records.
2.  Removed `EmployeeNumber` because it is an employee identifier rather
    than a useful predictive feature.
3.  Removed `EmployeeCount`, `Over18`, and `StandardHours` because they
    are constant columns.
4.  Separated the input features (`X`) from the target (`y`).
5.  Used numerical and categorical preprocessing pipelines:
    -   Numerical features: median imputation and standard scaling.
    -   Categorical features: most-frequent imputation and one-hot
        encoding.
6.  Split the data into training and testing sets using an **80:20
    stratified split** with `random_state=42`.
7.  Used preprocessing pipelines so that preprocessing was fitted on the
    training data and then applied to the test data.

After removing the identifier and constant columns, the feature matrix
contained 30 input features. The split produced 1,176 training records
and 294 testing records.

## 5. Machine Learning Algorithms

Five classification algorithms were implemented:

1.  **Logistic Regression** -- a linear classification model used as a
    baseline.
2.  **Decision Tree** -- a tree-based model that learns decision rules
    from the data.
3.  **K-Nearest Neighbors (KNN)** -- predicts a class using the nearest
    training examples.
4.  **Gaussian Naive Bayes** -- a probabilistic classifier based on
    Bayes' theorem and a Gaussian feature assumption.
5.  **Random Forest** -- an ensemble of decision trees whose predictions
    are combined.

## 6. Evaluation Metrics

Each model was evaluated using the following metrics:

-   **Accuracy:** proportion of all predictions that are correct.
-   **AUC:** area under the ROC curve; measures the model's ability to
    distinguish between the classes.
-   **Precision:** proportion of predicted attrition cases that are
    actually attrition cases.
-   **Recall:** proportion of actual attrition cases correctly
    identified.
-   **F1-score:** harmonic mean of precision and recall.
-   **MCC:** Matthews correlation coefficient, which considers all four
    confusion-matrix outcomes.

Because the target classes are imbalanced, accuracy is not considered on
its own. Precision, recall, F1-score, AUC, and MCC are also examined.

## 7. Model Evaluation Results

The following table reports the results recorded in
`results/model_evaluation_results.csv`.

  -------------------------------------------------------------------------------
  Model          Accuracy        AUC   Precision     Recall   F1-score        MCC
  ------------ ---------- ---------- ----------- ---------- ---------- ----------
  Logistic         86.05%     81.18%      61.54%     34.04%     43.84%      0.387
  Regression                                                           

  Decision         76.53%     61.05%      31.03%     38.30%     34.29%      0.204
  Tree                                                                 

  KNN              84.35%     59.46%      53.85%     14.89%     23.33%      0.222

  Gaussian         64.63%     70.32%      26.05%     65.96%     37.35%      0.226
  Naive Bayes                                                          

  Random           85.03%     80.37%      63.64%     14.89%     24.14%      0.256
  Forest                                                               
  -------------------------------------------------------------------------------

## 8. Results and Observations

-   **Logistic Regression** achieved the highest F1-score (43.84%), AUC
    (81.18%), accuracy (86.05%), and MCC (0.387) among the evaluated
    models.
-   **Gaussian Naive Bayes** achieved the highest recall (65.96%),
    meaning it identified the largest proportion of employees who
    actually left. Its precision was lower (26.05%), so more of its
    positive predictions were false positives.
-   **Decision Tree** achieved an F1-score of 34.29% and recall of
    38.30%.
-   **KNN** achieved an accuracy of 84.35%, but its recall (14.89%) and
    F1-score (23.33%) were comparatively low.
-   **Random Forest** achieved the highest precision (63.64%) but recall
    was 14.89%, indicating that it identified a relatively small
    proportion of actual attrition cases.

### Best Model

Based on the F1-score and AUC among these five evaluated models,
**Logistic Regression is the best overall model in this experiment**.
However, the choice depends on the business objective. If identifying as
many employees at risk of leaving as possible is the priority, Gaussian
Naive Bayes' higher recall may be useful despite its lower precision.

## 9. Visualizations

The `results/` directory contains the evaluation visualizations
generated by the notebook, including:

-   Metric comparison charts.
-   Confusion matrices for the five classifiers.
-   ROC curve comparison.

Open the image files in the `results/` directory to review the model
comparisons.

## 10. Project Structure

The repository is organized as follows (file names may be adjusted to
match the files actually present in the repository):

``` text
Employee_Attrition_Classification/
│
├── dataset/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── model/
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── knn.pkl
│   ├── gaussian_naive_bayes.pkl
│   └── random_forest.pkl
│
├── results/
│   ├── model_evaluation_results.csv
│   ├── metric comparison charts
│   ├── confusion matrix charts
│   └── roc_curve_comparison.png
│
├── Employee_Attrition_Analysis.ipynb
├── test_data.csv
├── requirements.txt
└── README.md
```

## 11. How to Run the Project

1.  Clone the repository:

    ``` bash
    git clone https://github.com/2026ct05173-bits/Employee_Attrition_Classification.git
    ```

2.  Move into the project directory:

    ``` bash
    cd Employee_Attrition_Classification
    ```

3.  Install the required packages:

    ``` bash
    pip install -r requirements.txt
    ```

4.  Launch Jupyter Notebook:

    ``` bash
    jupyter notebook
    ```

5.  Open `Employee_Attrition_Analysis.ipynb` and run the notebook cells.

## 12. Requirements

The project uses the following Python packages (versions recorded for
this project):

``` text
pandas==2.3.3
numpy==1.24.4
matplotlib==3.10.9
seaborn==0.13.2
scikit-learn==1.0.2
joblib==1.1.0
```

## 13. GitHub Repository

**Repository:**
[Employee_Attrition_Classification](https://github.com/2026ct05173-bits/Employee_Attrition_Classification)

## 14. Conclusion

This project implemented and compared five machine learning
classification algorithms for employee attrition prediction. Logistic
Regression provided the strongest overall balance according to F1-score
and AUC in the recorded test results, while Gaussian Naive Bayes
achieved the highest recall. The comparison demonstrates why multiple
evaluation metrics are important when working with an imbalanced
classification dataset.

------------------------------------------------------------------------

**Note:** Verify that all folders and file names shown in the project
structure exist in your GitHub repository. Add your name, BITS ID,
course details, and assignment number to the separate final PDF report
if required by your assignment instructions.
