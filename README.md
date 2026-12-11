# Telco Customer Churn Prediction

This CM2604 Machine Learning coursework project uses customer contract, billing and service information to predict churn. Each row represents one customer, and the target column, `Churn`, records whether they left (`Yes`) or stayed (`No`).

## Run the notebook

1. Open the repository folder in VS Code or Jupyter. The notebook reads the dataset from [data/Telco-Customer-Churn.csv](data/Telco-Customer-Churn.csv).
2. In your Python environment, install the dependencies with `python -m pip install pandas matplotlib "scikit-learn>=1.10" ipykernel`. The logistic regression tuning cell uses the `alpha` parameter.
3. Open [Telco_Customer_Churn.ipynb](Telco_Customer_Churn.ipynb), select the same Python environment as the kernel, and choose **Run All**. The [images folder](images/) contains exported charts.

## What the data shows

Of the 7,043 customers, 26.5% left. Churn ranged from 42.7% among month-to-month customers to 2.8% among two-year customers. Median tenure was 10 months for customers who left and 38 months for those who stayed.

## How the models were compared

The notebook uses a stratified 80/20 split, with 5,634 customers for training and 1,409 for testing. It excludes customer ID from the inputs. Each model pipeline fills missing numeric values with training medians, scales tenure and charges, and one-hot encodes text categories.

Five-fold cross-validation on the training set selected the settings with the highest average F1 for churn. The selected settings were 9 neighbours for KNN, alpha of 0.1 for logistic regression, and a maximum tree depth of 10 for random forest.

## Test results

Precision, recall and F1 refer to customers who left. Accuracy covers all test customers.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| KNN baseline | 75.9% | 0.544 | 0.559 | 0.551 |
| KNN tuned | 78.2% | 0.589 | 0.594 | 0.591 |
| Logistic regression baseline | **80.6%** | **0.657** | 0.559 | **0.604** |
| Logistic regression tuned | 80.3% | 0.651 | 0.559 | 0.601 |
| Random forest baseline | 78.2% | 0.614 | 0.484 | 0.541 |
| Random forest tuned | 79.5% | 0.644 | 0.508 | 0.568 |

Baseline logistic regression achieved the highest accuracy and F1. Tuned KNN caught the largest share of customers who left (59.4%), but a smaller share of its churn alerts were correct (58.9%).

## Limitations

The results come from one telecom dataset. Performance across customer groups is still unknown. Before using predictions for retention offers, a useful next step would be to compare missed churn rates for senior and non-senior customers.
