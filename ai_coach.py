import os
import google.generativeai as genai

def generate_career_advice(job_title, country, experience_level, education_level, primary_skill, risk_score, api_key=None):
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        return (
            "⚠️ **API Key Missing**: To get personalized AI career coaching, please provide a Gemini API Key.\n\n"
            "**General Advice based on your profile:**\n"
            f"- Since you are a {experience_level} {job_title} skilled in {primary_skill}, you face an automation risk of {risk_score*100:.1f}%.\n"
            "- **Upskilling**: Focus on human-centric skills (like leadership and complex problem solving) and AI augmentation (learning how to use AI tools in your workflow).\n"
            "- **Networking**: Building a strong professional network in {country} can open unlisted opportunities."
        )

    try:
        genai.configure(api_key=api_key)
        # Using gemini-1.5-flash for fast responses
        model = genai.GenerativeModel('gemini-1.5-flash')
        
        prompt = f"""
        You are an expert career coach and AI strategist.
        A user has just used an AI Automation Risk Predictor with the following profile:
        - Job Title: {job_title}
        - Country: {country}
        - Experience Level: {experience_level}
        - Education Level: {education_level}
        - Primary Skill: {primary_skill}
        - Predicted AI Automation Risk: {risk_score*100:.1f}%
        
        Provide a concise, 3-paragraph personalized career survival and upskilling strategy. 
        Focus on:
        1. How AI is specifically impacting their role and primary skill.
        2. What adjacent skills or technologies they should learn to stay relevant and reduce their risk.
        3. A brief, encouraging action plan.
        """
        
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ **Error generating advice**: {str(e)}\n\nPlease ensure your API key is valid and try again."
