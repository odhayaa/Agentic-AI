import re
from rapidfuzz import process
from sentence_transformers import SentenceTransformer, util
from fastapi import FastAPI
from pydantic import BaseModel
import spacy
from spacy.matcher import PhraseMatcher

# FastAPI app and request model

class ResumeRequest(BaseModel):
    text: str

app = FastAPI()

@app.get("/")
def root():
    return {"message": "API is running"}


# Core functions for each pipeline step
# ---- Core Pipeline ----
def run_pipeline(text: str):
    # Step 1: Clean
    clean_text = preprocess_resume(text)

    # Step 2: Extract
    # extracted = extract_skills_ner(clean_text)
    extracted = extract_skills(clean_text)

    # Step 3: Normalize
    normalized = normalize_skills(extracted)

    # Step 4: Infer
    enriched = enrich_skills(clean_text, normalized)

    # Final Output
    return {
        "explicit": extracted,
        "normalized": normalized,
        "inferred": enriched["inferred"],
        "final_skills": list(set(enriched["all_skills"]))
    }


# API endpoint to receive resume text and return extracted skills
# ---- API Endpoint ----
@app.post("/analyze")
def analyze_resume(request: ResumeRequest):
    raw_text = request.text

    result = run_pipeline(raw_text)
    return result


# Loading the model
model = SentenceTransformer('all-MiniLM-L6-v2')

# The skills listed for the model to infer from text.
INFERENCE_SKILLS = [
    "Python", "Machine Learning", "Cloud Computing",
    "Backend Development", "DevOps", "REST APIs"
]

skill_embeddings = model.encode(INFERENCE_SKILLS, convert_to_tensor=True)

CANONICAL_SKILLS = [
    "Python", "Java", "JavaScript", "AWS",
    "Docker", "Kubernetes", "SQL",
    "Machine Learning", "Deep Learning",
    "Flask", "Django", "React"
]

NORMALIZATION_MAP = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "py": "Python",
    "python3": "Python",
    "aws ec2": "AWS",
    "amazon web services": "AWS",
    "docker containers": "Docker"
}

SKILL_RELATIONS = {
    "Flask": ["Python", "REST APIs", "Backend Development"],
    "Django": ["Python", "Web Development"],
    "TensorFlow": ["Machine Learning", "Deep Learning", "Python"],
    "PyTorch": ["Machine Learning", "Deep Learning", "Python"],
    "AWS": ["Cloud Computing", "DevOps"],
    "Docker": ["Containerization", "DevOps"],
    "Kubernetes": ["Container Orchestration", "DevOps"]
}

# Precompute embeddings
canonical_embeddings = model.encode(CANONICAL_SKILLS, convert_to_tensor=True)

def normalize_embedding(skill):
    skill_embedding = model.encode(skill, convert_to_tensor=True)

    similarities = util.cos_sim(skill_embedding, canonical_embeddings)
    best_idx = similarities.argmax()

    return CANONICAL_SKILLS[int(best_idx)]

def normalize_fuzzy(skill, canonical_skills, threshold=85):
    match, score, _ = process.extractOne(skill, canonical_skills)

    if score >= threshold:
        return match
    return skill



def normalize_rule_based(skill):
    skill_lower = skill.lower().strip()
    return NORMALIZATION_MAP.get(skill_lower, skill)

def normalize_skill(skill):
    # Step 1: Rule-based
    skill = normalize_rule_based(skill)

    # Step 2: Fuzzy match
    skill = normalize_fuzzy(skill, CANONICAL_SKILLS)

    # Step 3: Embedding match
    skill = normalize_embedding(skill)

    return skill

def normalize_skills(skill_list):
    normalized = [normalize_skill(s) for s in skill_list]

    # Deduplicate + sort
    return sorted(list(set(normalized)))


# Spacy-based skill extraction using PhraseMatcher
nlp = spacy.load("en_core_web_sm")
matcher = PhraseMatcher(nlp.vocab)

patterns = [nlp.make_doc(skill) for skill in CANONICAL_SKILLS]
matcher.add("SKILLS", patterns)

def extract_skills(text):
    doc = nlp(text)
    matches = matcher(doc)

    skills = set()
    for match_id, start, end in matches:
        skills.add(doc[start:end].text)

    return list(skills)


def clean_resume_text(text: str) -> str:
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-ASCII (optional, but helps)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    # Normalize spacing
    text = re.sub(r'[ \t]+', ' ', text)

    # Normalize newlines (preserve structure)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Trim whitespace
    text = text.strip()

    return text

def normalize_sections(text: str) -> str:
    # Standardize common section headers
    replacements = {
        "SKILLS": "Skills",
        "EXPERIENCE": "Experience",
        "EDUCATION": "Education",
        "PROJECTS": "Projects"
    }

    for k, v in replacements.items():
        text = re.sub(rf'\b{k}\b', v, text, flags=re.IGNORECASE)

    return text

def remove_noise(text: str) -> str:
    # Remove emails
    text = re.sub(r'\S+@\S+', '', text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    return text

def preprocess_resume(text: str) -> str:
    text = clean_resume_text(text)
    text = normalize_sections(text)
    text = remove_noise(text)
    return text

def infer_from_rules(skills):
    inferred = []

    for skill in skills:
        if skill in SKILL_RELATIONS:
            inferred.extend(SKILL_RELATIONS[skill])

    return list(set(inferred))

def infer_from_text(text, threshold=0.5):
    text_embedding = model.encode(text, convert_to_tensor=True)

    similarities = util.cos_sim(text_embedding, skill_embeddings)[0]

    inferred = []
    for i, score in enumerate(similarities):
        if score > threshold:
            inferred.append(INFERENCE_SKILLS[i])

    return inferred

def enrich_skills(text, extracted_skills):
    rule_inferred = infer_from_rules(extracted_skills)
    embedding_inferred = infer_from_text(text)

    all_skills = set(extracted_skills + rule_inferred + embedding_inferred)

    return {
        "explicit": extracted_skills,
        "inferred": list(set(rule_inferred + embedding_inferred)),
        "all_skills": list(all_skills)
    }

# The following is just for testing the pipeline with a sample resume text

raw_text = """
John   Doe

Software Engineer

SKILLS: Python,   Java, AWS, Docker

Experience:
Built APIs using Flask...
"""

clean_text = preprocess_resume(raw_text)

print(clean_text)

# text = "Experienced in Python, AWS, Docker, and Kubernetes"

print(extract_skills(clean_text))

raw_skills = [
    "aws ec2", "Amazon Web Services",
    "docker containers", "js", "Python3"
]

print(normalize_skills(raw_skills))

text = """
Built REST APIs using Flask and deployed applications on AWS.
"""

extracted = ["Flask", "AWS"]

result = enrich_skills(text, extracted)

print(result)

resume_text = preprocess_resume(raw_text)

result = run_pipeline(resume_text)

print(result)