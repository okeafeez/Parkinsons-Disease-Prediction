# Parkinson's Disease Prediction

## Project Overview
This project aims to develop a machine learning model to predict Parkinson's disease based on biomedical voice measurements. It demonstrates key data analysis and machine learning skills, including data preprocessing, exploratory data analysis (EDA), model training, and evaluation.

## Dataset
The dataset used in this project is the 'Parkinsons Data Set' from the UCI Machine Learning Repository [1]. It comprises a range of biomedical voice measurements from individuals, some with Parkinson's disease (PD) and some healthy. The primary goal is to discriminate healthy individuals from those with PD based on these measurements.

## Project Structure
```
Parkinson_Disease_Prediction/
├── data/
│   └── parkinsons.data
├── notebooks/
│   ├── parkinsons_prediction.py
│   └── parkinsons_eda.py
├── README.md
└── requirements.txt
```

## Installation
To run this project, you need Python 3.x and the following libraries. You can install them using pip:

```bash
pip install -r requirements.txt
```

## Usage
1.  **Clone the repository:**
    ```bash
    git clone <your-github-repo-url>
    cd Parkinson_Disease_Prediction
    ```
2.  **Ensure the dataset is in place:** The `parkinsons.data` file should be in the `data/` directory. It is automatically downloaded and placed there if you follow the project setup.

3.  **Run the EDA script:**
    Navigate to the `notebooks` directory and run the `parkinsons_eda.py` script to generate exploratory data analysis plots.
    ```bash
    cd notebooks
    python parkinsons_eda.py
    ```
    This will generate `eda_plots.png` in the `notebooks` directory.

4.  **Run the prediction script:**
    In the same `notebooks` directory, run the `parkinsons_prediction.py` script to train and evaluate the machine learning model.
    ```bash
    python parkinsons_prediction.py
    ```
    This will output model evaluation metrics to the console and save a `feature_importances.png` plot in the `notebooks` directory.

## Results
### Model Performance
The RandomForestClassifier model achieved an accuracy of approximately 95% on the test set. Below is a summary of the classification report:

```
              precision    recall  f1-score   support

           0       1.00      0.71      0.83         7
           1       0.94      1.00      0.97        32

    accuracy                           0.95        39
   macro avg       0.97      0.86      0.90        39
weighted avg       0.95      0.95      0.95        39
```

### Feature Importances
![Feature Importances](https://private-us-east-1.manuscdn.com/sessionFile/Ak24grklYeOcEUVsngKQDx/sandbox/mJYBFhlgor1NuK24ycrIdJ-images_1754864747313_na1fn_L2hvbWUvdWJ1bnR1L1BhcmtpbnNvbl9EaXNlYXNlX1ByZWRpY3Rpb24vZmVhdHVyZV9pbXBvcnRhbmNlcw.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvQWsyNGdya2xZZU9jRVVWc25nS1FEeC9zYW5kYm94L21KWUJGaGxnb3IxTnVLMjR5Y3JJZEotaW1hZ2VzXzE3NTQ4NjQ3NDczMTNfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwxQmhjbXRwYm5OdmJsOUVhWE5sWVhObFgxQnlaV1JwWTNScGIyNHZabVZoZEhWeVpWOXBiWEJ2Y25SaGJtTmxjdy5wbmciLCJDb25kaXRpb24iOnsiRGF0ZUxlc3NUaGFuIjp7IkFXUzpFcG9jaFRpbWUiOjE3OTg3NjE2MDB9fX1dfQ__&Key-Pair-Id=K2HSFNDJXOU9YS&Signature=U5RrUM2YHStpV5Q~ZXds0sqq6KUnAbN2IWMyebd6FUQoip-sXuyD9G6P9m6q28Ge1k3x0f6Ts3QGJsjPuTvgehez7ip~t7EafOnIlqTMlwiB6hTihjIuK6iHNH1EAYrILbBbW78OELJd8~ltsRi86cXpNevc591Jcllf5lAf8iqE7HmB7pTGp2yy2Jb6qXyBuu-woIYB2HW2tmNnmztkDg-sWd-Y8IQ4E7zRoIYTAeOnWlzrnAVQDEXGpUD~8nI16zkH7XZIoGXXB1e42JLgWScXkxhHKwwe-0FPjxOWK7ZZFcRbEk926zBq-88v1Ws4Nqls~ydaL71tMr2Geqgbjw__)

### Exploratory Data Analysis (EDA)
![EDA Plots](https://private-us-east-1.manuscdn.com/sessionFile/Ak24grklYeOcEUVsngKQDx/sandbox/mJYBFhlgor1NuK24ycrIdJ-images_1754864747314_na1fn_L2hvbWUvdWJ1bnR1L1BhcmtpbnNvbl9EaXNlYXNlX1ByZWRpY3Rpb24vZWRhX3Bsb3Rz.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUvQWsyNGdya2xZZU9jRVVWc25nS1FEeC9zYW5kYm94L21KWUJGaGxnb3IxTnVLMjR5Y3JJZEotaW1hZ2VzXzE3NTQ4NjQ3NDczMTRfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwxQmhjbXRwYm5OdmJsOUVhWE5sWVhObFgxQnlaV1JwWTNScGIyNHZaV1JoWDNCc2IzUnoucG5nIiwiQ29uZGl0aW9uIjp7IkRhdGVMZXNzVGhhbiI6eyJBV1M6RXBvY2hUaW1lIjoxNzk4NzYxNjAwfX19XX0_&Key-Pair-Id=K2HSFNDJXOU9YS&Signature=bqDnW2w7vSZrKh2XjKhCkkAD4wIT5xNUh5MxdRyO85TYZQMVZlFPI~vkLaH8XAqyf2VPw92RhUEPWX27yAAhAcC~EVKdTWqIy6ssJiMtzw5SZcTt6bgFEXM1e7JN7A-JszkvRbKBFnHVjfvjqiK9UD~7hU4ZvC-MaPZK7yfj9dGAl--0zstzAc0wLGKsMS~e5nsmh2anN6bf3GbJu78FJntW2sIHerqgAJUes3cAYV2F-8a-ic0f6svA2Puik2SNBXIl6t9Zg1xMKlvymVsAqO00QhPVj-ewS3uwA-OdJVjNLrH2dqW8cthVz8fB~vPy9iwm2SynwW6gpI5snT1FKQ__)

## References
[1] Little, M. (2007). Parkinsons [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59C74.

