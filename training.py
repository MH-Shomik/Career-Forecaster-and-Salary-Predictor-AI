import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from xgboost import XGBRegressor

print("Loading dataset...")
df = pd.read_csv('Future of Jobs AI Dataset.csv')

X = df[['job_title', 'country', 'experience_level', 'education_level', 'primary_skill']]
y_risk = df['ai_risk_score']
y_salary = df['salary']

nom_features = ['job_title', 'country', 'primary_skill']
ord_features = ['experience_level', 'education_level']

exp_order = ['Entry', 'Mid', 'Senior']
edu_order = ['Bachelor', 'Master', 'PhD']

preprocessor = ColumnTransformer(
    transformers=[
        ('nom', OneHotEncoder(handle_unknown='ignore'), nom_features),
        ('ord', OrdinalEncoder(categories=[exp_order, edu_order]), ord_features)
    ])

# XGBoost Pipelines
risk_pipe = Pipeline([
    ('pre', preprocessor),
    ('reg', XGBRegressor(random_state=42, n_jobs=-1))
])

salary_pipe = Pipeline([
    ('pre', preprocessor),
    ('reg', XGBRegressor(random_state=42, n_jobs=-1))
])

X_train, X_test, yr_train, yr_test = train_test_split(X, y_risk, test_size=0.2, random_state=42)
_, _, ys_train, ys_test = train_test_split(X, y_salary, test_size=0.2, random_state=42)

# Hyperparameter Tuning using GridSearchCV
param_grid = {
    'reg__n_estimators': [100, 200],
    'reg__max_depth': [3, 5, 7],
    'reg__learning_rate': [0.05, 0.1]
}

print("Tuning Risk Model...")
risk_grid = GridSearchCV(risk_pipe, param_grid, cv=3, scoring='r2', n_jobs=-1)
risk_grid.fit(X_train, yr_train)
best_risk_model = risk_grid.best_estimator_
print(f"Best Risk Model Params: {risk_grid.best_params_}")

print("Tuning Salary Model...")
salary_grid = GridSearchCV(salary_pipe, param_grid, cv=3, scoring='r2', n_jobs=-1)
salary_grid.fit(X_train, ys_train)
best_salary_model = salary_grid.best_estimator_
print(f"Best Salary Model Params: {salary_grid.best_params_}")

# Evaluation
print(f"Risk Model R2: {best_risk_model.score(X_test, yr_test):.4f}")
print(f"Salary Model R2: {best_salary_model.score(X_test, ys_test):.4f}")

# Export
joblib.dump(best_risk_model, 'xgb_risk_model.pkl')
joblib.dump(best_salary_model, 'xgb_salary_model.pkl')
print("Models saved successfully.")
