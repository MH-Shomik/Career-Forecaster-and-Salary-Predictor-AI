import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import shap
import matplotlib.pyplot as plt
from ai_coach import generate_career_advice

# Ensure matplotlib plays nicely with Streamlit
plt.style.use('dark_background')

# Load models and data
@st.cache_resource
def load_data() -> tuple:
    """Load the dataset and the trained XGBoost models."""
    df = pd.read_csv('Future of Jobs AI Dataset.csv')
    risk_model = joblib.load('xgb_risk_model.pkl')
    salary_model = joblib.load('xgb_salary_model.pkl')
    return df, risk_model, salary_model

st.set_page_config(page_title="AI Job Impact Predictor", layout="wide")

try:
    df, risk_model, salary_model = load_data()
except Exception as e:
    st.error("Models are still training or missing. Please wait for training to complete.")
    st.stop()

# Custom CSS for Premium UI
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2.5rem;
        color: #00ffcc;
    }
</style>
""", unsafe_allow_html=True)

st.title("🚀 Career Forecaster & Salary Predictor AI")
st.markdown("Navigate the future of work with predictive AI. See your automation risk, estimate your salary, and get personalized upskilling advice.")

# Sidebar
st.sidebar.header("Your Professional Profile")
job_title = st.sidebar.selectbox("Job Title", sorted(df['job_title'].unique()))
country = st.sidebar.selectbox("Country", sorted(df['country'].unique()))
exp_level = st.sidebar.selectbox("Experience Level", ['Entry', 'Mid', 'Senior'])
edu_level = st.sidebar.selectbox("Education", ['Bachelor', 'Master', 'PhD'])
skill = st.sidebar.selectbox("Primary Skill", sorted(df['primary_skill'].unique()))

st.sidebar.markdown("---")
st.sidebar.header("AI Coach Integration")
api_key = st.sidebar.text_input("Gemini API Key (Optional)", type="password", help="Enter your free Gemini API key to unlock personalized career advice.")

# Input Mapping
input_data = pd.DataFrame({
    'job_title': [job_title],
    'country': [country],
    'experience_level': [exp_level],
    'education_level': [edu_level],
    'primary_skill': [skill]
})

risk_pred = risk_model.predict(input_data)[0]
salary_pred = salary_model.predict(input_data)[0]

# Metrics
col1, col2 = st.columns(2)
with col1:
    st.metric("Predicted Automation Risk", f"{risk_pred*100:.1f}%")
    if risk_pred > 0.7:
        st.error("High Risk Scenario: Targeted upskilling recommended.")
    elif risk_pred > 0.4:
        st.warning("Moderate Risk Scenario: Structural augmentation expected.")
    else:
        st.success("Low Risk Scenario: Strong structural stability.")

with col2:
    st.metric("Predicted Monthly Salary", f"${salary_pred:,.2f}")

st.divider()

# Explainable AI (SHAP)
st.subheader("🧠 Explainable AI: What's Driving Your Risk?")
st.markdown("This waterfall chart explains how each part of your profile impacts your automation risk compared to the average baseline.")

try:
    # Get preprocessor from pipeline
    preprocessor = risk_model.named_steps['pre']
    regressor = risk_model.named_steps['reg']
    
    # Transform input
    if hasattr(preprocessor, 'transform'):
        X_transformed = preprocessor.transform(input_data)
        
        # Determine if sparse or dense
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()
            
        # Extract feature names
        cat_features = preprocessor.named_transformers_['nom'].get_feature_names_out()
        ord_features = ['experience_level', 'education_level']
        all_features = list(cat_features) + ord_features
        
        explainer = shap.TreeExplainer(regressor)
        shap_values = explainer(X_transformed)
        shap_values.feature_names = all_features
        
        fig, ax = plt.subplots(figsize=(10, 4))
        shap.plots.waterfall(shap_values[0], show=False)
        # Style the plot for dark mode
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')
        for text in plt.gca().texts:
            text.set_color('white')
        st.pyplot(fig)
except Exception as e:
    st.warning(f"SHAP visualization could not be generated. Details: {e}")

st.divider()

# Generative AI Career Coach
st.subheader("💡 AI Career Coach: Upskilling Strategy")
with st.spinner("Generating personalized advice..."):
    advice = generate_career_advice(job_title, country, exp_level, edu_level, skill, risk_pred, api_key)
    st.markdown(advice)

st.divider()

# Interactive Plotly Visualizations
st.subheader(f"📊 Global Insights for {job_title}")

filtered_df = df[df['job_title'] == job_title]

col3, col4 = st.columns(2)
with col3:
    risk_by_exp = filtered_df.groupby('experience_level')['ai_risk_score'].mean().reset_index()
    risk_by_exp['experience_level'] = pd.Categorical(risk_by_exp['experience_level'], categories=['Entry', 'Mid', 'Senior'], ordered=True)
    risk_by_exp = risk_by_exp.sort_values('experience_level')
    
    fig_risk = px.bar(risk_by_exp, x='experience_level', y='ai_risk_score', 
                      title="Avg Automation Risk by Experience",
                      labels={'ai_risk_score': 'Risk Score', 'experience_level': 'Experience'},
                      color='ai_risk_score', color_continuous_scale='Reds')
    fig_risk.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
    st.plotly_chart(fig_risk, use_container_width=True)

with col4:
    salary_by_exp = filtered_df.groupby('experience_level')['salary'].mean().reset_index()
    salary_by_exp['experience_level'] = pd.Categorical(salary_by_exp['experience_level'], categories=['Entry', 'Mid', 'Senior'], ordered=True)
    salary_by_exp = salary_by_exp.sort_values('experience_level')
    
    fig_sal = px.line(salary_by_exp, x='experience_level', y='salary', markers=True,
                      title="Avg Monthly Salary by Experience",
                      labels={'salary': 'Salary ($)', 'experience_level': 'Experience'},
                      line_shape='spline')
    fig_sal.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
    fig_sal.update_traces(line_color='#00ffcc', marker=dict(size=10, color='white'))
    st.plotly_chart(fig_sal, use_container_width=True)

st.subheader("🌍 Salary & Risk Distribution Globally")
geo_df = df.groupby('country').agg({'salary': 'mean', 'ai_risk_score': 'mean'}).reset_index()
fig_geo = px.scatter(geo_df, x='ai_risk_score', y='salary', color='country', size='salary',
                     hover_name='country', title="Country-wise AI Risk vs Salary",
                     labels={'ai_risk_score': 'AI Risk Score', 'salary': 'Avg Salary'})
fig_geo.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
st.plotly_chart(fig_geo, use_container_width=True)