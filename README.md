# 🚀 Career Forecaster & Salary Predictor AI

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-orange)
![Generative AI](https://img.shields.io/badge/GenAI-Google%20Gemini-green)
![Data Viz](https://img.shields.io/badge/Data%20Viz-Plotly%20%7C%20SHAP-purple)
![Frontend](https://img.shields.io/badge/Frontend-Streamlit-red)

A comprehensive, end-to-end Machine Learning web application designed to forecast a professional's **AI automation risk** and **expected monthly salary** based on their profile. This project goes beyond basic prediction by breaking open the "black box" of AI with explainability (SHAP) and offering actionable, personalized career advice via Large Language Models (LLMs).

---

## 🎯 The Problem
As Artificial Intelligence rapidly transforms the global job market, professionals across all industries face high uncertainty. **"Will my job be automated?"** and **"How much is my skill set actually worth today?"** are two of the most critical questions for the modern workforce. 

Currently, individuals rely on generic career blogs or static salary surveys that lack personalized, data-driven insight.

## 💡 The Solution
This application solves that problem by leveraging historical data and cutting-edge predictive AI. 
1. **Predictive Modeling:** It evaluates a user's Job Title, Country, Experience, Education, and Primary Skill to accurately predict their specific risk of automation and expected salary.
2. **Explainability:** It doesn't just give a score; it visually explains exactly *why* a user received that score so they can understand their weak points.
3. **Actionable Coaching:** It integrates Generative AI to act as a personalized career coach, providing a tailored upskilling strategy based on the predictive model's output.

---

## 🛠️ Technical Skills Demonstrated
This project was built to demonstrate a full-stack data science and machine learning engineering workflow:

- **Advanced Machine Learning (XGBoost):** Shifted from standard Random Forest to gradient boosting frameworks. Implemented `GridSearchCV` for rigorous hyperparameter tuning and cross-validation, achieving an R² score of ~0.89 on both models.
- **Explainable AI (XAI):** Integrated **SHAP (SHapley Additive exPlanations)** to interpret complex tree-based models and render local feature importance via waterfall charts.
- **Generative AI Integration:** Used the `google-generativeai` SDK to dynamically generate context-aware prompts combining structured ML outputs with unstructured LLM reasoning.
- **Interactive Data Visualization:** Replaced static charts with **Plotly** to build interactive, responsive global data distributions.
- **Full-Stack Prototyping:** Engineered a polished, interactive frontend using **Streamlit** with custom CSS styling for a premium user experience.

---

## ✨ Key Features
- **Live ML Predictions:** Instant inference using serialized `joblib` pipelines.
- **Dynamic SHAP Waterfall Charts:** Visual breakdown of features driving automation risk.
- **Gemini Career Coach:** Seamless integration with Google Gemini for personalized career survival strategies.
- **Global Insights Dashboard:** Interactive 3D and geographic Plotly charts for macro-level market trends.

---

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/MH-Shomik/Career-Forecaster-and-Salary-Predictor-AI.git
cd Career-Forecaster-and-Salary-Predictor-AI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python -m streamlit run app.py
```

### 4. (Optional) Unlock Generative AI Coaching
To use the AI Career Coach feature, obtain a free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/) and paste it into the sidebar of the application.

---

*Designed and developed by Mehedi Hassan Shomik.*
