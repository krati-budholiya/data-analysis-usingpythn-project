import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import pdfplumber
from docx import Document
st.set_page_config(page_title="Resume Analyzer", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp { background-color:#0f1724; color:#e6eef8; }
h1,h2,h3,h4,h5 { color:#dff3ff; }
.card { padding:12px; border-radius:10px; margin-bottom:12px; }
.card-1 { background:linear-gradient(90deg,#FF6B6B,#FF9F43); color:white; }
.card-2 { background:linear-gradient(90deg,#4ECDC4,#00B894); color:white; }
.card-3 { background:linear-gradient(90deg,#5567FF,#9D4EDD); color:white; }
</style>
""", unsafe_allow_html=True)

def python_score(exp, projects, certs, edu_level="B.Tech"):
    weights = {
        "High School": 0,
        "Diploma": 2,
        "B.Tech": 5,
        "B.Sc": 4,
        "M.Tech": 8,
        "M.Sc": 7,
        "PhD": 10
    }
    bonus = weights.get(edu_level, 5)
    score = (exp * 8) + (projects * 5) + (certs * 3) + bonus
    return min(100, round(score, 2))

def read_pdf_text(file):
    try:
        with pdfplumber.open(file) as pdf:
            text = [p.extract_text() or "" for p in pdf.pages]
        return "\n".join(text)
    except:
        return ""

def read_docx_text(file):
    try:
        doc = Document(file)
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    except:
        return ""
@st.cache_data
def load_csv(f):
    return pd.read_csv(f)

def load_uploaded_file(u):
    if u is None:
        return pd.DataFrame()
    if u.name.endswith(".csv"):
        return load_csv(u)
    return pd.DataFrame()

def ensure_numeric(df):
    for col in ['experience_years', 'projects_count', 'certifications_count', 'resume_score']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

# ------------------------------------------------------------
# SKILL PROCESSING
# ------------------------------------------------------------
def build_skill_series(df):
    if "skills" not in df.columns:
        return pd.Series([], dtype=int)
    all_skills = []
    for s in df["skills"].dropna():
        parts = [p.strip().lower() for p in str(s).split(",") if p.strip()]
        all_skills.extend(parts)
    return pd.Series(all_skills).value_counts()

GENERIC = [
    "python","sql","excel","pandas","numpy","matplotlib","seaborn","scikit-learn",
    "tensorflow","keras","pytorch","nlp","java","c++","aws","azure","git","linux",
    "tableau","power bi","html","css","javascript"
]

def extract_skills(text, dataset_top):
    text = text.lower()
    candidates = set(GENERIC + dataset_top)
    return [c for c in candidates if c in text]

def skill_gap(user, dataset):
    user = set(user)
    dataset = set(dataset)
    return sorted(user & dataset), sorted(dataset - user)

def role_suggestions(df, user_skills):
    if "role_applied" not in df.columns or "skills" not in df.columns:
        return []
    user_skills = set(user_skills)
    output = []
    for role, grp in df.groupby("role_applied"):
        series = build_skill_series(grp).head(15).index.tolist()
        role_set = set(series)
        overlap = len(user_skills & role_set)
        match = round((overlap / max(1, len(role_set))) * 100, 2)
        output.append({
            "role": role,
            "match": match,
            "overlap": overlap,
            "skills": series[:6]
        })
    return sorted(output, key=lambda x: x["match"], reverse=True)
st.sidebar.title("Upload Dataset")
upl = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if upl is None:
    df = pd.DataFrame({
        "name":["Alice","Bob","Carol"],
        "role_applied":["Data Analyst","ML Engineer","Data Scientist"],
        "skills":["Python, SQL","TensorFlow, Python","Python, ML"],
        "experience_years":[1,4,3],
        "projects_count":[2,5,4],
        "certifications_count":[1,2,1],
        "education_level":["B.Tech","M.Tech","B.Tech"],
        "resume_score":[60,80,75]
    })
else:
    df = load_uploaded_file(upl)

df = ensure_numeric(df)

# ------------------------------------------------------------
# SIDEBAR MENU
# ------------------------------------------------------------
menu = st.sidebar.radio("Go to:", [
    "Home", "Visualize", "Heatmap",
    "Analyze Resume (File)", "Analyze Resume (Manual)",
    "Skill Gap", "Role Suggestion",
    "Score Estimator", "Search & Filter", "Summary"
])

# ------------------------------------------------------------
# HOME PAGE
# ------------------------------------------------------------
if menu == "Home":
    st.title("🔎 Resume Analyzer")
    st.markdown("Pure Python scoring — No Machine Learning.")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card card-1"><h4>🔍 Resume Scoring</h4><div>Rule-based score</div></div>', unsafe_allow_html=True)
    c2.markdown('<div class="card card-2"><h4>🧩 Skill Gap</h4><div>Missing skills detector</div></div>', unsafe_allow_html=True)
    c3.markdown('<div class="card card-3"><h4>🎯 Role Suggestions</h4><div>Best-fit job roles</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Dataset Top Skills")
    ss = build_skill_series(df)
    if not ss.empty:
        st.bar_chart(ss.head(20))
    else:
        st.info("No skills column found.")

# ------------------------------------------------------------
# VISUALIZE
# ------------------------------------------------------------
elif menu == "Visualize":
    st.title("📊 Visualizations — Premium Dashboard")

    if df.empty:
        st.warning("Upload dataset CSV to visualize.")
    else:

        # 1. Top Roles
        st.subheader("1️⃣ Top 15 Roles")
        if 'role_applied' in df.columns:
            roles = df['role_applied'].value_counts().head(15)
            fig = px.bar(roles, x=roles.values, y=roles.index, orientation='h',
                         color=roles.values, color_continuous_scale="Aggrnyl")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No 'role_applied' column found.")

        # 2. Top Skills
        st.subheader("2️⃣ Top 20 Skills")
        ss = build_skill_series(df)
        if not ss.empty:
            fig2 = px.bar(ss.head(20), x=ss.head(20).values, y=ss.head(20).index,
                          orientation='h', color=ss.head(20).values)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No skills column found.")

        # 3. Gender Pie Chart
        st.subheader("3️⃣ Gender Distribution")
        if 'gender' in df.columns:
            g = df['gender'].value_counts()
            fig3 = px.pie(names=g.index, values=g.values, hole=0.4)
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("No gender column found.")

        # 4. Education Bar Chart
        st.subheader("4️⃣ Education Level Distribution")
        if 'education_level' in df.columns:
            edu = df['education_level'].value_counts()
            fig4 = px.bar(edu, x=edu.index, y=edu.values)
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("No education_level column found.")

        # 5. Experience vs Score
        st.subheader("5️⃣ Experience vs Resume Score")
        if 'experience_years' in df.columns and 'resume_score' in df.columns:
            fig5 = px.scatter(df, x="experience_years", y="resume_score",
                              color="projects_count" if 'projects_count' in df.columns else None)
            st.plotly_chart(fig5, use_container_width=True)
        else:
            st.info("Need experience_years & resume_score columns.")

        # 6. City Score
        st.subheader("6️⃣ City-wise Average Resume Score")
        if 'city' in df.columns:
            city_avg = df.groupby("city")['resume_score'].mean().sort_values(ascending=False)
            fig6 = px.bar(city_avg, x=city_avg.values, y=city_avg.index,
                          orientation='h')
            st.plotly_chart(fig6, use_container_width=True)
        else:
            st.info("No city column found.")

# ------------------------------------------------------------
# HEATMAP
# ------------------------------------------------------------
elif menu == "Heatmap":
    st.title("Correlation Heatmap")
    if df.empty:
        st.warning("Upload dataset CSV to generate heatmap.")
    else:
        dfn = df.select_dtypes(include=[np.number])
        if dfn.shape[1] < 2:
            st.error("Need at least 2 numeric columns.")
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(dfn.corr(), annot=True, cmap="coolwarm", fmt=".2f")
            st.pyplot(fig)

# ------------------------------------------------------------
# ANALYZE RESUME (FILE)
# ------------------------------------------------------------
elif menu == "Analyze Resume (File)":
    st.title("Analyze Resume — Upload")
    file = st.file_uploader("Upload PDF/DOCX", type=["pdf", "docx"])

    if file:
        text = read_pdf_text(file) if file.name.endswith(".pdf") else read_docx_text(file)
        st.text(text[:1200])

        dataset_top = build_skill_series(df).head(50).index.tolist()
        extracted = extract_skills(text, dataset_top)

        st.subheader("Skills Found")
        st.write(", ".join(extracted))

        col1, col2, col3 = st.columns(3)
        exp = col1.number_input("Experience", 0.0)
        proj = col2.number_input("Projects", 0)
        cert = col3.number_input("Certifications", 0)
        edu = st.selectbox("Education", ["High School","Diploma","B.Tech","B.Sc","M.Tech","M.Sc","PhD"])

        score = python_score(exp, proj, cert, edu)
        st.success(f"Predicted Score: {score}/100")

        top15 = build_skill_series(df).head(15).index.tolist()
        present, missing = skill_gap(extracted, top15)

        st.write("Present:", present)
        st.write("Missing:", missing)

        st.subheader("Role Suggestions")
        roles = role_suggestions(df, extracted)
        for r in roles[:5]:
            st.write(f"**{r['role']}** — {r['match']}% match")

# ------------------------------------------------------------
# MANUAL ANALYSIS
# ------------------------------------------------------------
elif menu == "Analyze Resume (Manual)":
    st.title("Manual Resume Analysis")

    skills_in = st.text_input("Enter skills:")
    exp = st.number_input("Experience", 0.0)
    proj = st.number_input("Projects", 0)
    cert = st.number_input("Certifications", 0)
    edu = st.selectbox("Education", ["High School","Diploma","B.Tech","B.Sc","M.Tech","M.Sc","PhD"])

    if st.button("Analyze"):
        user = [s.strip().lower() for s in skills_in.split(",")]
        sc = python_score(exp, proj, cert, edu)
        st.success(f"Score: {sc}/100")

        top15 = build_skill_series(df).head(15).index.tolist()
        p, m = skill_gap(user, top15)
        st.write("Present:", p)
        st.write("Missing:", m)

# ------------------------------------------------------------
# SKILL GAP PAGE
# ------------------------------------------------------------
elif menu == "Skill Gap":
    st.title("Skill Gap")
    txt = st.text_input("Enter skills:")
    if txt:
        user = [s.strip().lower() for s in txt.split(",")]
        top15 = build_skill_series(df).head(15).index.tolist()
        p, m = skill_gap(user, top15)
        st.write("Present:", p)
        st.write("Missing:", m)
elif menu == "Role Suggestion":
    st.title("Role Suggestions")
    skills_in = st.text_input("Enter skills:")
    if skills_in:
        user = [s.strip().lower() for s in skills_in.split(",")]
        roles = role_suggestions(df, user)
        for r in roles[:5]:
            st.write(f"{r['role']} — {r['match']}% match")
elif menu == "Score Estimator":
    st.title("Score Estimator")

    exp = st.number_input("Experience", 0.0)
    proj = st.number_input("Projects", 0)
    cert = st.number_input("Certifications", 0)
    edu = st.selectbox("Education", ["High School","Diploma","B.Tech","B.Sc","M.Tech","M.Sc","PhD"])

    if st.button("Compute Score"):
        st.success(f"Score: {python_score(exp, proj, cert, edu)}")
elif menu == "Search & Filter":
    st.title("Search & Filter")
    q = st.text_input("Enter search keyword:")
    
    df2 = df.copy()
    if q:
        df2 = df2[df2.apply(lambda row: row.astype(str).str.contains(q, case=False).any(), axis=1)]

    st.dataframe(df2)
elif menu == "Summary":
    st.title("Dataset Summary")
    st.write(df.describe(include='all'))
