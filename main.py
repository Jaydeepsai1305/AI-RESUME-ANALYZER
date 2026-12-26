from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import json

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Gemini API key not found!")

# Initialize Gemini
client = genai.Client(api_key=GEMINI_API_KEY)

# Initialize FastAPI
app = FastAPI(title="AI Resume Analyzer")

# Static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")


# Home page
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


# Test Gemini connection
@app.get("/test-gemini")
def test_gemini():
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents="Say Hello! I am building an AI Resume Analyzer."
        )

        return {"response": response.text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Resume analysis prompt
ANALYSIS_PROMPT = """
You are an expert technical resume reviewer.

Analyze the attached PDF resume carefully.

Return STRICT JSON ONLY in this format:

{
  "candidate_name": "string",
  "overall_score": 0,
  "summary": "2-3 sentence assessment",
  "key_skills_found": ["skill1", "skill2"],
  "missing_or_weak_areas": ["area1", "area2"],
  "suggestions": ["suggestion1", "suggestion2", "suggestion3"]
}

Rules:
- Score must be between 0 and 100.
- Evaluate clarity, structure, skills and experience.
- Give practical suggestions.
- Do not invent candidate experience.
- Return only valid JSON.
"""


# Upload and analyze resume
@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)):

    # Validate PDF
    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    pdf_bytes = await file.read()

    if not pdf_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded PDF is empty."
        )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(
                    data=pdf_bytes,
                    mime_type="application/pdf"
                ),
                ANALYSIS_PROMPT
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        raw_text = response.text.strip()

        analysis = json.loads(raw_text)

        return {
            "filename": file.filename,
            "analysis": analysis
        }

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Gemini returned invalid JSON."
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Resume analysis failed: {str(e)}"
        )

    finally:
        await file.close()
