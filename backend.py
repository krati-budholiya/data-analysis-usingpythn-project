import pandas as pd
import pdfplumber
from docx import Document

# ----------------- Load uploaded file -----------------
def load_uploaded_file(uploaded_file):
    if uploaded_file is None:
        return pd.DataFrame()  # empty

    if uploaded_file.type == "text/csv":
        return pd.read_csv(uploaded_file)

    elif uploaded_file.type == "application/pdf":
        text_data = []
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                text_data.append(page.extract_text())
        return pd.DataFrame({"resume_text": text_data})

    elif uploaded_file.type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/msword"]:
        doc = Document(uploaded_file)
        text_data = [p.text for p in doc.paragraphs if p.text.strip() != ""]
        return pd.DataFrame({"resume_text": text_data})

    return pd.DataFrame()

# ----------------- Process resume data -----------------
def process_resume_data(df):
    processed = {}

    if df.empty:
        return processed

    # Roles
    if 'role_applied' in df.columns:
        processed['role_counts'] = df['role_applied'].value_counts()

    # Skills
    if 'skills' in df.columns:
        all_skills = []
        for s in df['skills']:
            all_skills.extend([x.strip() for x in s.split(',')])
        processed['skill_counts'] = pd.Series(all_skills).value_counts()

    # Experience
    if 'experience_years' in df.columns:
        processed['experience_summary'] = df['experience_years'].describe()

    # Education
    if 'education_level' in df.columns:
        processed['education_counts'] = df['education_level'].value_counts()

    # Resume score
    if 'resume_score' in df.columns:
        processed['score_counts'] = df['resume_score']

    return processed
