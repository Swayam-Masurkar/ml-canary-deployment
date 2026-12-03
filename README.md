

\# ML Canary Deployment with Drift Detection and Automated Rollback



\## Project Overview



A machine learning deployment safety framework that gradually

introduces candidate models, monitors model performance and

incoming data distributions, and automatically rolls back to

a stable model when predefined safety conditions are violated.



\## Use Case



Credit Card Fraud Detection.



\## Machine Learning Models



\- Model A: Logistic Regression (Baseline)

\- Model B: Random Forest (Candidate)



\## Main Features



\- Configurable canary traffic allocation

\- Batch transaction simulation

\- Model performance monitoring

\- Data drift detection using KL Divergence

\- Automated rollback

\- Flask monitoring dashboard

\- PostgreSQL monitoring and event storage



\## Technology Stack



Python 3.11, Pandas, NumPy, Scikit-learn, Flask,

PostgreSQL, SciPy, Pytest, Git and Docker.



\## Dataset



Credit Card Fraud Detection Dataset:



https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud



Download the dataset and place creditcard.csv inside the dataset folder.



The dataset is not included in this GitHub repository.



\## Installation



```powershell

py -3.11 -m venv venv

.\\venv\\Scripts\\Activate.ps1

pip install -r requirements-lock.txt

```



Create a local .env file using .env.example.



\## Team Collaboration



See CONTRIBUTING.md for branching, commits and pull request guidelines.



\## Project Status



Under development.



