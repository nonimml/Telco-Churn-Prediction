## Datasets and EDA
### Task 1 — Exploratory Data Analysis
Dataset source: data/Telco-Customer-Churn.csv


```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
display(df.head())
```

    Rows: 7043
    Columns: 21



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>customerID</th>
      <th>gender</th>
      <th>SeniorCitizen</th>
      <th>Partner</th>
      <th>Dependents</th>
      <th>tenure</th>
      <th>PhoneService</th>
      <th>MultipleLines</th>
      <th>InternetService</th>
      <th>OnlineSecurity</th>
      <th>...</th>
      <th>DeviceProtection</th>
      <th>TechSupport</th>
      <th>StreamingTV</th>
      <th>StreamingMovies</th>
      <th>Contract</th>
      <th>PaperlessBilling</th>
      <th>PaymentMethod</th>
      <th>MonthlyCharges</th>
      <th>TotalCharges</th>
      <th>Churn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>7590-VHVEG</td>
      <td>Female</td>
      <td>0</td>
      <td>Yes</td>
      <td>No</td>
      <td>1</td>
      <td>No</td>
      <td>No phone service</td>
      <td>DSL</td>
      <td>No</td>
      <td>...</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>Month-to-month</td>
      <td>Yes</td>
      <td>Electronic check</td>
      <td>29.85</td>
      <td>29.85</td>
      <td>No</td>
    </tr>
    <tr>
      <th>1</th>
      <td>5575-GNVDE</td>
      <td>Male</td>
      <td>0</td>
      <td>No</td>
      <td>No</td>
      <td>34</td>
      <td>Yes</td>
      <td>No</td>
      <td>DSL</td>
      <td>Yes</td>
      <td>...</td>
      <td>Yes</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>One year</td>
      <td>No</td>
      <td>Mailed check</td>
      <td>56.95</td>
      <td>1889.5</td>
      <td>No</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3668-QPYBK</td>
      <td>Male</td>
      <td>0</td>
      <td>No</td>
      <td>No</td>
      <td>2</td>
      <td>Yes</td>
      <td>No</td>
      <td>DSL</td>
      <td>Yes</td>
      <td>...</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>Month-to-month</td>
      <td>Yes</td>
      <td>Mailed check</td>
      <td>53.85</td>
      <td>108.15</td>
      <td>Yes</td>
    </tr>
    <tr>
      <th>3</th>
      <td>7795-CFOCW</td>
      <td>Male</td>
      <td>0</td>
      <td>No</td>
      <td>No</td>
      <td>45</td>
      <td>No</td>
      <td>No phone service</td>
      <td>DSL</td>
      <td>Yes</td>
      <td>...</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>No</td>
      <td>No</td>
      <td>One year</td>
      <td>No</td>
      <td>Bank transfer (automatic)</td>
      <td>42.30</td>
      <td>1840.75</td>
      <td>No</td>
    </tr>
    <tr>
      <th>4</th>
      <td>9237-HQITU</td>
      <td>Female</td>
      <td>0</td>
      <td>No</td>
      <td>No</td>
      <td>2</td>
      <td>Yes</td>
      <td>No</td>
      <td>Fiber optic</td>
      <td>No</td>
      <td>...</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>Month-to-month</td>
      <td>Yes</td>
      <td>Electronic check</td>
      <td>70.70</td>
      <td>151.65</td>
      <td>Yes</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 21 columns</p>
</div>



```python
df.info()

print("\nValues in the Churn column:")
print(df["Churn"].value_counts(dropna=False))
```

    <class 'pandas.DataFrame'>
    RangeIndex: 7043 entries, 0 to 7042
    Data columns (total 21 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   customerID        7043 non-null   str    
     1   gender            7043 non-null   str    
     2   SeniorCitizen     7043 non-null   int64  
     3   Partner           7043 non-null   str    
     4   Dependents        7043 non-null   str    
     5   tenure            7043 non-null   int64  
     6   PhoneService      7043 non-null   str    
     7   MultipleLines     7043 non-null   str    
     8   InternetService   7043 non-null   str    
     9   OnlineSecurity    7043 non-null   str    
     10  OnlineBackup      7043 non-null   str    
     11  DeviceProtection  7043 non-null   str    
     12  TechSupport       7043 non-null   str    
     13  StreamingTV       7043 non-null   str    
     14  StreamingMovies   7043 non-null   str    
     15  Contract          7043 non-null   str    
     16  PaperlessBilling  7043 non-null   str    
     17  PaymentMethod     7043 non-null   str    
     18  MonthlyCharges    7043 non-null   float64
     19  TotalCharges      7043 non-null   str    
     20  Churn             7043 non-null   str    
    dtypes: float64(1), int64(2), str(18)
    memory usage: 1.1 MB
    
    Values in the Churn column:
    Churn
    No     5174
    Yes    1869
    Name: count, dtype: int64



```python
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate customer IDs:", df["customerID"].duplicated().sum())

# Treat empty strings and strings containing only spaces as missing.
df = df.replace(r"^\s*$", pd.NA, regex=True)

# Convert charges to numbers. Unreadable values become missing.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

missing = df.isna().sum()
print("\nColumns with missing values:")
print(missing[missing > 0])

# Inspect customers whose total charges are missing.
display(df.loc[df["TotalCharges"].isna(), ["tenure", "MonthlyCharges", "TotalCharges"]].head())
```

    Duplicate rows: 0
    Duplicate customer IDs: 0
    
    Columns with missing values:
    TotalCharges    11
    dtype: int64



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>tenure</th>
      <th>MonthlyCharges</th>
      <th>TotalCharges</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>488</th>
      <td>0</td>
      <td>52.55</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>753</th>
      <td>0</td>
      <td>20.25</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>936</th>
      <td>0</td>
      <td>80.85</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1082</th>
      <td>0</td>
      <td>25.75</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1340</th>
      <td>0</td>
      <td>56.05</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>



```python
churn_counts = df["Churn"].value_counts()
churn_percent = df["Churn"].value_counts(normalize=True) * 100

churn_summary = pd.DataFrame({
    "Customers": churn_counts,
    "Percentage": churn_percent.round(1)
})

display(churn_summary)

churn_counts.plot(kind="bar", rot=0, color=["steelblue", "darkorange"])
plt.title("How many customers stayed or left?")
plt.xlabel("Churn")
plt.ylabel("Number of customers")
plt.tight_layout()
plt.show()
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Customers</th>
      <th>Percentage</th>
    </tr>
    <tr>
      <th>Churn</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>No</th>
      <td>5174</td>
      <td>73.5</td>
    </tr>
    <tr>
      <th>Yes</th>
      <td>1869</td>
      <td>26.5</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](Telco_Customer_Churn_files/Telco_Customer_Churn_4_1.png)
    



```python
contract_counts = pd.crosstab(df["Contract"], df["Churn"])

contract_summary = pd.DataFrame({
    "Total customers": contract_counts.sum(axis=1),
    "Customers who left": contract_counts["Yes"]
})

contract_summary["Churn rate (%)"] = (
    100 * contract_summary["Customers who left"]
    / contract_summary["Total customers"]
).round(1)

contract_summary = contract_summary.sort_values("Churn rate (%)", ascending=False)
display(contract_summary)

contract_summary["Churn rate (%)"].plot(kind="bar", rot=0, color="steelblue")
plt.title("Churn rate by contract type")
plt.xlabel("Contract type")
plt.ylabel("Customers who left (%)")
plt.tight_layout()
plt.show()
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Total customers</th>
      <th>Customers who left</th>
      <th>Churn rate (%)</th>
    </tr>
    <tr>
      <th>Contract</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Month-to-month</th>
      <td>3875</td>
      <td>1655</td>
      <td>42.7</td>
    </tr>
    <tr>
      <th>One year</th>
      <td>1473</td>
      <td>166</td>
      <td>11.3</td>
    </tr>
    <tr>
      <th>Two year</th>
      <td>1695</td>
      <td>48</td>
      <td>2.8</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](Telco_Customer_Churn_files/Telco_Customer_Churn_5_1.png)
    



```python
print("Median tenure in months:")
print(df.groupby("Churn")["tenure"].median())

df.boxplot(column="tenure", by="Churn", grid=False)
plt.suptitle("")
plt.title("Customer tenure by churn status")
plt.xlabel("Did the customer leave?")
plt.ylabel("Tenure (months)")
plt.tight_layout()
plt.show()
```

    Median tenure in months:
    Churn
    No     38.0
    Yes    10.0
    Name: tenure, dtype: float64



    
![png](Telco_Customer_Churn_files/Telco_Customer_Churn_6_1.png)
    


## Task 1 findings

- The dataset contains 7043 customer records and 21 columns.
  I found 0 duplicate customer IDs and 11 missing values in TotalCharges.
- Overall, 26.5% of customers churned.
- Month-to-month had the highest churn rate at 42.7%,
  compared with 2.8% for Two year.
- Customers who left had a median tenure of 10 months.
  Customers who stayed had a median tenure of 38 months.

## Preprocessing


```python
X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"]

display(X.head(3))
display(y.head(3))

print("Input columns:", X.shape[1])
print("Target column:", y.name)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>gender</th>
      <th>SeniorCitizen</th>
      <th>Partner</th>
      <th>Dependents</th>
      <th>tenure</th>
      <th>PhoneService</th>
      <th>MultipleLines</th>
      <th>InternetService</th>
      <th>OnlineSecurity</th>
      <th>OnlineBackup</th>
      <th>DeviceProtection</th>
      <th>TechSupport</th>
      <th>StreamingTV</th>
      <th>StreamingMovies</th>
      <th>Contract</th>
      <th>PaperlessBilling</th>
      <th>PaymentMethod</th>
      <th>MonthlyCharges</th>
      <th>TotalCharges</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Female</td>
      <td>0</td>
      <td>Yes</td>
      <td>No</td>
      <td>1</td>
      <td>No</td>
      <td>No phone service</td>
      <td>DSL</td>
      <td>No</td>
      <td>Yes</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>Month-to-month</td>
      <td>Yes</td>
      <td>Electronic check</td>
      <td>29.85</td>
      <td>29.85</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Male</td>
      <td>0</td>
      <td>No</td>
      <td>No</td>
      <td>34</td>
      <td>Yes</td>
      <td>No</td>
      <td>DSL</td>
      <td>Yes</td>
      <td>No</td>
      <td>Yes</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>One year</td>
      <td>No</td>
      <td>Mailed check</td>
      <td>56.95</td>
      <td>1889.50</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Male</td>
      <td>0</td>
      <td>No</td>
      <td>No</td>
      <td>2</td>
      <td>Yes</td>
      <td>No</td>
      <td>DSL</td>
      <td>Yes</td>
      <td>Yes</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>No</td>
      <td>Month-to-month</td>
      <td>Yes</td>
      <td>Mailed check</td>
      <td>53.85</td>
      <td>108.15</td>
    </tr>
  </tbody>
</table>
</div>



    0     No
    1     No
    2    Yes
    Name: Churn, dtype: str


    Input columns: 19
    Target column: Churn



```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training customers:", len(X_train))
print("Test customers:", len(X_test))
```

    Training customers: 5634
    Test customers: 1409



```python
train_charges = X_train["TotalCharges"]
median_charge = train_charges.median()

print("Missing before:", train_charges.isna().sum())
print("Training median:", median_charge)

filled_charges = train_charges.fillna(median_charge)
print("Missing after:", filled_charges.isna().sum())
```

    Missing before: 8
    Training median: 1398.125
    Missing after: 0



```python
from sklearn.preprocessing import OneHotEncoder

# Find the columns that contain text categories.
categorical_columns = X_train.select_dtypes(exclude="number").columns
print(categorical_columns.tolist())

# Preview one-hot encoding for the first five training customers.
display(pd.get_dummies(X_train["Contract"].head(5), prefix="Contract", dtype=int))

# Save the encoder for the model pipeline.
encoder = OneHotEncoder(handle_unknown="ignore")
```

    ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod']



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Contract_Month-to-month</th>
      <th>Contract_Two year</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3738</th>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3151</th>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4860</th>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3867</th>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3810</th>
      <td>1</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>



```python
from sklearn.preprocessing import StandardScaler

numeric_columns = ["tenure", "MonthlyCharges", "TotalCharges"]
scaler = StandardScaler()

display(X_train[numeric_columns].head(3))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>tenure</th>
      <th>MonthlyCharges</th>
      <th>TotalCharges</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3738</th>
      <td>35</td>
      <td>49.20</td>
      <td>1701.65</td>
    </tr>
    <tr>
      <th>3151</th>
      <td>15</td>
      <td>75.10</td>
      <td>1151.55</td>
    </tr>
    <tr>
      <th>4860</th>
      <td>13</td>
      <td>40.55</td>
      <td>590.35</td>
    </tr>
  </tbody>
</table>
</div>



```python
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# First fill missing values, then scale the numbers.
numeric_steps = Pipeline([
    ("fill_missing", SimpleImputer(strategy="median")),
    ("scale", scaler)
])

# Apply the appropriate steps to each group of columns.
preprocessor = ColumnTransformer([
    ("numeric", numeric_steps, numeric_columns),
    ("categorical", encoder, categorical_columns)
], remainder="passthrough")

#display(preprocessor)
print("Preprocessing steps are ready.")
```

    Preprocessing steps are ready.


## Baseline Models


```python
from sklearn.neighbors import KNeighborsClassifier

knn_model = Pipeline([
    ("preprocessing", preprocessor),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])

knn_model.fit(X_train, y_train)

print("Baseline KNN trained on", len(X_train), "customers.")
```

    Baseline KNN trained on 5634 customers.



```python
from sklearn.linear_model import LogisticRegression

logistic_model = Pipeline([
    ("preprocessing", preprocessor),
    ("logistic", LogisticRegression())
])

logistic_model.fit(X_train, y_train)

print("Baseline logistic regression trained on", len(X_train), "customers.")
```

    Baseline logistic regression trained on 5634 customers.



```python
from sklearn.ensemble import RandomForestClassifier

forest_model = Pipeline([
    ("preprocessing", preprocessor),
    ("forest", RandomForestClassifier(random_state=42))
])

forest_model.fit(X_train, y_train)

print("Baseline random forest trained on", len(X_train), "customers.")
```

    Baseline random forest trained on 5634 customers.



```python
from sklearn.model_selection import cross_val_score
from sklearn.metrics import f1_score, make_scorer

churn_f1 = make_scorer(f1_score, pos_label="Yes")

baseline_models = {
    "KNN": knn_model,
    "Logistic Regression": logistic_model,
    "Random Forest": forest_model
}

for name, model in baseline_models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring=churn_f1)
    print(name, "average F1:", round(scores.mean(), 3))
```

    KNN average F1: 0.547
    Logistic Regression average F1: 0.598
    Random Forest average F1: 0.549


## Tuned models


```python
from sklearn.model_selection import GridSearchCV

knn_search = GridSearchCV(
    knn_model,
    param_grid={"knn__n_neighbors": [3, 5, 9]},
    scoring=churn_f1,
    cv=5
)

knn_search.fit(X_train, y_train)
tuned_knn = knn_search.best_estimator_

print("Best number of neighbours:", knn_search.best_params_["knn__n_neighbors"])
print("Best average F1:", round(knn_search.best_score_, 3))
```

    Best number of neighbours: 9
    Best average F1: 0.566



```python
logistic_search = GridSearchCV(
    logistic_model,
    param_grid={"logistic__alpha": [10, 1, 0.1]},
    scoring=churn_f1,
    cv=5
)

logistic_search.fit(X_train, y_train)
tuned_logistic = logistic_search.best_estimator_

print("Best alpha:", logistic_search.best_params_["logistic__alpha"])
print("Best average F1:", round(logistic_search.best_score_, 3))
```

    Best alpha: 0.1
    Best average F1: 0.599



```python
forest_search = GridSearchCV(
    forest_model,
    param_grid={"forest__max_depth": [5, 10, None]},
    scoring=churn_f1,
    cv=5
)

forest_search.fit(X_train, y_train)
tuned_forest = forest_search.best_estimator_

print("Best maximum depth:", forest_search.best_params_["forest__max_depth"])
print("Best average F1:", round(forest_search.best_score_, 3))
```

    Best maximum depth: 10
    Best average F1: 0.571



```python
from sklearn.metrics import precision_score, recall_score, f1_score

models = {
    "KNN baseline": knn_model,
    "KNN tuned": tuned_knn,
    "Logistic regression baseline": logistic_model,
    "Logistic regression tuned": tuned_logistic,
    "Random forest baseline": forest_model,
    "Random forest tuned": tuned_forest
}

for name, model in models.items():
    predictions = model.predict(X_test)

    precision = precision_score(y_test, predictions, pos_label="Yes")
    recall = recall_score(y_test, predictions, pos_label="Yes")
    f1 = f1_score(y_test, predictions, pos_label="Yes")

    print(f"{name}: precision={precision:.3f}, recall={recall:.3f}, F1={f1:.3f}")
```

    KNN baseline: precision=0.544, recall=0.559, F1=0.551
    KNN tuned: precision=0.589, recall=0.594, F1=0.591
    Logistic regression baseline: precision=0.657, recall=0.559, F1=0.604
    Logistic regression tuned: precision=0.651, recall=0.559, F1=0.601
    Random forest baseline: precision=0.614, recall=0.484, F1=0.541
    Random forest tuned: precision=0.644, recall=0.508, F1=0.568


## Evaluation


```python
from sklearn.metrics import precision_score, recall_score, f1_score

models = {
    "KNN baseline": knn_model,
    "KNN tuned": tuned_knn,
    "Logistic regression baseline": logistic_model,
    "Logistic regression tuned": tuned_logistic,
    "Random forest baseline": forest_model,
    "Random forest tuned": tuned_forest
}

for name, model in models.items():
    predictions = model.predict(X_test)

    precision = precision_score(y_test, predictions, pos_label="Yes")
    recall = recall_score(y_test, predictions, pos_label="Yes")
    f1 = f1_score(y_test, predictions, pos_label="Yes")

    print(f"{name}: precision={precision:.3f}, recall={recall:.3f}, F1={f1:.3f}")
```

    KNN baseline: precision=0.544, recall=0.559, F1=0.551
    KNN tuned: precision=0.589, recall=0.594, F1=0.591
    Logistic regression baseline: precision=0.657, recall=0.559, F1=0.604
    Logistic regression tuned: precision=0.651, recall=0.559, F1=0.601
    Random forest baseline: precision=0.614, recall=0.484, F1=0.541
    Random forest tuned: precision=0.644, recall=0.508, F1=0.568


Baseline logistic regression achieved the highest test F1 score (0.604). Tuning improved F1 for KNN (0.551 to 0.591) and random forest (0.541 to 0.568), while logistic regression dropped slightly to 0.601. Tuned KNN had the highest recall, identifying 59.4% of customers who actually left.

## Ethics and limitations

### Ethics during development

I removed `customerID` from the model inputs because it identifies individual customers. I evaluated both precision and recall because prediction errors affect customers in different ways. A false positive could lead to unwanted contact, while a false negative could mean a customer misses a useful retention offer.

### Limitations

I tested the models on one telecom dataset, so their performance may differ for another provider. Even tuned KNN, which had the highest recall, identified only 59.4% of customers who left. I also measured performance across all customers together, so I do not yet know whether the models make more errors for some groups than others.

### After deployment

Once actual churn outcomes become available, I would track precision and recall over time and compare missed churn rates for senior and non-senior customers. If one group consistently misses out on retention offers, I would investigate the gap before relying on the model for those decisions. I would also give customers a way to opt out of retention messages.
