import re
from openai import OpenAI
from dotenv import load_dotenv
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load API key from .env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

# Cosine similarity
def get_similarity(resume, job):
    vectorizer = CountVectorizer().fit_transform([resume, job])
    similarity = cosine_similarity(vectorizer)[0][1]
    return similarity

# GPT-based summary + suggestions
def get_gpt_feedback(resume, job_description):
    prompt = f"""
    You are a helpful AI assistant. A user is applying for this job:

    Job Description:
    {job_description}

    Their Resume:
    {resume}

    1. Summarize their resume in 3 bullet points.
    2. Suggest 2 new bullet points they could add to better match the job.
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=500
    )

    return response.choices[0].message.content

# ------------------------
# Sample inputs (you can replace these)
resume = """Python developer with experience in data analysis, machine learning, and NLP. Built tools to streamline workflows and automate tasks."""
job = """We are seeking a data analyst with strong Python skills, experience in NLP, and the ability to present insights to stakeholders."""

# Clean inputs
resume_clean = clean_text(resume)
job_clean = clean_text(job)

# Similarity score
score = get_similarity(resume_clean, job_clean)
print(f"Similarity score: {score:.2f}")

# GPT Suggestions
gpt_response = get_gpt_feedback(resume, job)
print("\n--- GPT Suggestions ---\n")
print(gpt_response)

