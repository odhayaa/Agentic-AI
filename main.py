from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_ollama import ChatOllama
import json
import re

from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi import UploadFile, File, HTTPException
import pdfplumber
import docx
import textract
import tempfile
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

class PromptRequest(BaseModel):
    prompt: str

# ---- Setup ----
llm = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)
model="gpt-4o-mini"
app = FastAPI()

class ResumeRequest(BaseModel):
    text: str


# ---- Prompts ----

# clean_prompt = ChatPromptTemplate.from_template("""
# You are a resume preprocessing assistant. Focus on computer science and software engineering skills.

# Clean and normalize the following resume text:
# - Remove emails, URLs
# - Fix spacing
# - Normalize section headers

# Return ONLY cleaned text.

# Resume:
# {input}
# """)

# extract_prompt = ChatPromptTemplate.from_template("""
# Extract all explicit technical skills from the resume.

# Return ONLY a valid JSON list.
# Example:
# ["Python", "AWS", "Docker"]

# Resume:
# {input}
# """)

# normalize_prompt = ChatPromptTemplate.from_template("""
# Return ONLY a valid JSON array.

# DO NOT include:
# - explanations
# - comments
# - text before or after JSON

# Correct format:
# ["Python", "AWS"]

# Skills:
# {input}
# """)

# infer_prompt = ChatPromptTemplate.from_template("""
# Given resume text and explicit skills, infer additional skills.

# Return ONLY valid JSON:

# {{
#   "inferred": [...],
#   "final_skills": [...]
# }}

# Resume:
# {text}

# Explicit Skills:
# {skills}
# """)


# ---- Parsers ----
text_parser = StrOutputParser()

def extract_json(text):
    """
    Extract JSON safely from messy LLM output
    """
    try:
        return json.loads(text)
    except:
        # Try to extract JSON block
        match = re.search(r'\{.*\}|\[.*\]', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                pass

    return None

# # ---- Chains ----
# clean_chain = clean_prompt | llm | text_parser
# extract_chain = extract_prompt | llm | text_parser
# normalize_chain = normalize_prompt | llm | text_parser
# infer_chain = infer_prompt | llm | text_parser

clean_response = llm.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "You are a resume preprocessing assistant. Focus on computer science and software engineering skills."},
        {"role": "user", "content": "Clean and normalize the following resume text:\n- Remove emails, URLs\n- Fix spacing\n- Normalize section headers\n\nReturn ONLY cleaned text.\n\nResume:\nJohn   Doe\n\nSoftware Engineer\n\nSKILLS: Python,   Java, AWS, Docker"}
        
    ],
    
    temperature=0
)
extract_response = llm.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "Extract all explicit technical skills from the resume.\n\nReturn ONLY a valid JSON list.\nExample:\n[\"Python\", \"AWS\", \"Docker\"]"},
        {"role": "user", "content": "Resume:\nJohn   Doe\n\nSoftware Engineer\n\nSKILLS: Python,   Java, AWS, Docker"}
        
    ],
    temperature=0
)
normalize_response = llm.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "Return ONLY a valid JSON array.\n\nDO NOT include:\n- explanations\n- comments\n- text before or after JSON\n\nCorrect format:\n[\"Python\", \"AWS\"]"},
        {"role": "user", "content": "Skills:\n[\"Python\", \"AWS\", \"Docker\"]"}
    ],
    temperature=0
)
infer_response = llm.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "Given resume text and explicit skills, infer additional skills.\n\nReturn ONLY valid JSON:\n\n{\n  \"inferred\": [...],\n  \"final_skills\": [...]\n}\n\nResume:\n{text}\n\nExplicit Skills:\n{skills}"}
    ],
    temperature=0
)

def clean_response(text):
    response = llm.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a resume preprocessing assistant."}, # Focus on computer science and software engineering skills.
            {"role": "user", "content": f"""Clean and normalize the following resume text:
- Remove emails, URLs
- Fix spacing
- Normalize section headers

Return ONLY cleaned text.

Resume:
{text}"""}
        ],
        temperature=0
    )

    return response.choices[0].message.content

def extract_response(text):
    response = llm.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Extract all explicit technical skills from the resume. Return ONLY a valid JSON list."},
            {"role": "user", "content": f"Resume:\n{text}"}
        ],
        temperature=0
    )
    return response.choices[0].message.content

def normalize_response(skills):
    response = llm.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return ONLY a valid JSON array."},
            {"role": "user", "content": f"Skills:\n{skills}"}
        ],
        temperature=0
    )
    return response.choices[0].message.content

def infer_response(text, skills):
    response = llm.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """
            You are a resume skill inference engine.

            Given resume text and explicit skills, infer additional relevant technical skills.

            Return ONLY valid JSON.

            Required format:
            {
            "inferred": ["skill1", "skill2"],
            "final_skills": ["skill1", "skill2"]
            }

            Do not include explanations.
            Do not use markdown.
            Do not wrap in ```json.
            """
            },
            {"role": "user", "content": f"Resume:\n{text}\n\nSkills:\n{skills}"}
        ],
        temperature=0
    )
    return response.choices[0].message.content

# ---- Agent ----

class ResumeAgent:

    def safe_json(self, func, input_data):
        raw = func(input_data) if input_data is not None else func(None)

        print("\nRAW OUTPUT:\n", raw)

        if isinstance(raw, (list, dict)):
            return raw

        parsed = extract_json(raw)

        if parsed is not None:
            return parsed

        print("\n⚠️ RAW LLM OUTPUT:\n", raw)
        return []

    def run(self, text: str):
        # Step 1: Clean
        cleaned = clean_response(text)

        # # Step 2: Extract
        # extracted = self.safe_json(extract_response, {"input": cleaned})
    
        # # Step 3: Normalize
        # normalized = self.safe_json(normalize_response, {"input": extracted})

        extracted = self.safe_json(extract_response, cleaned)
        normalized = self.safe_json(normalize_response, extracted)

        inferred_output = self.safe_json(
            lambda _: infer_response(cleaned, normalized),
            None
        )



        # Step 4: Infer
        # inferred_output = self.safe_json(
        #     infer_response,
        #     {
        #         "text": cleaned,
        #         "skills": normalized
        #     }
        # )

        return {
            "cleaned_text": cleaned,
            "explicit": extracted,
            "normalized": normalized,
            "inferred": inferred_output.get("inferred", {}),
            "final_skills": inferred_output.get("final_skills", [])
        }
    
def extract_text_from_file(file: UploadFile) -> str:
    filename = file.filename.lower()

    try:
        # ---- PDF ----
        if filename.endswith(".pdf"):
            with pdfplumber.open(file.file) as pdf:
                text = "\n".join(
                    page.extract_text() or "" for page in pdf.pages
                )
            return text

        # ---- DOCX ----
        elif filename.endswith(".docx"):
            doc = docx.Document(file.file)
            return "\n".join([para.text for para in doc.paragraphs])

        # ---- DOC (older format) ----
        elif filename.endswith(".doc"):
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                tmp.write(file.file.read())
                tmp_path = tmp.name

            text = textract.process(tmp_path).decode("utf-8")
            os.remove(tmp_path)
            return text

        # ---- TXT fallback ----
        elif filename.endswith(".txt"):
            return file.file.read().decode("utf-8")

        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File processing error: {str(e)}")

# ---- API ----

agent = ResumeAgent()

# @app.get("/")
# def root():
#     return {"message": "Ollama Resume Skill Extractor Running. POST to /analyze with resume text."}

@app.post("/analyze")
def analyze_resume(request: ResumeRequest):
    return agent.run(request.text)

@app.post("/prompt")
def handle_prompt(req: PromptRequest):
    return {"response": f"You said: {req.prompt}"}

@app.post("/analyze-file")
async def analyze_file(file: UploadFile = File(...)):
    text = extract_text_from_file(file)

    if not text.strip():
        raise HTTPException(status_code=400, detail="No readable text found")
    
    if file.size and file.size > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large")
    
    text = text.replace("\x00", " ").strip()

    return agent.run(text)

@app.get("/")
def home():
    return FileResponse("index.html")



