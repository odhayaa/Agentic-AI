from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_ollama import ChatOllama
import json
import re

# ---- Setup ----
llm = ChatOllama(
    model="llama3",   # or mistral, llama3:8b, etc.
    temperature=0
)

app = FastAPI()

class ResumeRequest(BaseModel):
    text: str


# ---- Prompts ----

clean_prompt = ChatPromptTemplate.from_template("""
You are a resume preprocessing assistant.

Clean and normalize the following resume text:
- Remove emails, URLs
- Fix spacing
- Normalize section headers

Return ONLY cleaned text.

Resume:
{input}
""")

extract_prompt = ChatPromptTemplate.from_template("""
Extract all explicit technical skills from the resume.

Return ONLY a valid JSON list.
Example:
["Python", "AWS", "Docker"]

Resume:
{input}
""")

normalize_prompt = ChatPromptTemplate.from_template("""
Return ONLY a valid JSON array.

DO NOT include:
- explanations
- comments
- text before or after JSON

Correct format:
["Python", "AWS"]

Skills:
{input}
""")

infer_prompt = ChatPromptTemplate.from_template("""
Given resume text and explicit skills, infer additional skills.

Return ONLY valid JSON:

{{
  "inferred": [...],
  "final_skills": [...]
}}

Resume:
{text}

Explicit Skills:
{skills}
""")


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

# ---- Chains ----
clean_chain = clean_prompt | llm | text_parser
extract_chain = extract_prompt | llm | text_parser
normalize_chain = normalize_prompt | llm | text_parser
infer_chain = infer_prompt | llm | text_parser


# ---- Agent ----

class ResumeAgent:

    def safe_json(self, chain, payload):
        raw = chain.invoke(payload)

        # If already parsed (rare case)
        if isinstance(raw, (list, dict)):
            return raw

        parsed = extract_json(raw)

        if parsed is not None:
            return parsed

        print("\n⚠️ RAW LLM OUTPUT:\n", raw)

        # fallback: return empty safe structure
        return []

    def run(self, text: str):
        # Step 1: Clean
        cleaned = clean_chain.invoke({"input": text})

        # Step 2: Extract
        extracted = self.safe_json(extract_chain, {"input": cleaned})

        # Step 3: Normalize
        normalized = self.safe_json(normalize_chain, {"input": extracted})

        # Step 4: Infer
        inferred_output = self.safe_json(
            infer_chain,
            {
                "text": cleaned,
                "skills": normalized
            }
        )

        return {
            "cleaned_text": cleaned,
            "explicit": extracted,
            "normalized": normalized,
            "inferred": inferred_output.get("inferred", []),
            "final_skills": inferred_output.get("final_skills", [])
        }


# ---- API ----

agent = ResumeAgent()

@app.get("/")
def root():
    return {"message": "Ollama Resume Skill Extractor Running. POST to /analyze with resume text."}

@app.post("/analyze")
def analyze_resume(request: ResumeRequest):
    return agent.run(request.text)