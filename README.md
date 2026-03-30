# career-compass-ai-project
from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional
import uuid
from datetime import datetime, timezone
from emergentintegrations.llm.chat import LlmChat, UserMessage


ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

app = FastAPI()
api_router = APIRouter(prefix="/api")


class StudentProfileInput(BaseModel):
    name: str
    age: int
    education_level: str
    academic_scores: dict
    favorite_subjects: List[str]
    academic_strengths: List[str]
    interests: List[str]
    skills: List[str]
    personality_traits: List[str]
    dream_jobs: List[str]
    work_preferences: List[str]
    salary_expectations: str


class StudentProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    age: int
    education_level: str
    academic_scores: dict
    favorite_subjects: List[str]
    academic_strengths: List[str]
    interests: List[str]
    skills: List[str]
    personality_traits: List[str]
    dream_jobs: List[str]
    work_preferences: List[str]
    salary_expectations: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CareerRecommendation(BaseModel):
    career_title: str
    description: str
    match_score: int
    required_subjects: List[str]
    skill_roadmap: List[str]
    recommended_courses: List[str]
    salary_range: str
    job_market_trend: str
    growth_outlook: str
    category: str


class CareerAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    student_id: str
    student_name: str
    recommendations: List[CareerRecommendation]
    analysis_summary: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


@api_router.get("/")
async def root():
    return {"message": "AI Career Guidance API"}


@api_router.post("/student/profile", response_model=StudentProfile)
async def create_student_profile(profile_input: StudentProfileInput):
    profile = StudentProfile(**profile_input.model_dump())
    doc = profile.model_dump()
    doc['created_at'] = doc['created_at'].isoformat()
    
    await db.student_profiles.insert_one(doc)
    return profile


@api_router.post("/career/analyze")
async def analyze_career(profile_input: StudentProfileInput):
    try:
        api_key = os.environ.get('EMERGENT_LLM_KEY')
        if not api_key:
            raise HTTPException(status_code=500, detail="API key not configured")
        
        profile = StudentProfile(**profile_input.model_dump())
        profile_doc = profile.model_dump()
        profile_doc['created_at'] = profile_doc['created_at'].isoformat()
        await db.student_profiles.insert_one(profile_doc)
        
        chat = LlmChat(
            api_key=api_key,
            session_id=f"career_analysis_{profile.id}",
            system_message="You are an expert career counselor and guidance advisor with deep knowledge of various career paths, educational requirements, skill development, and job market trends. Provide personalized, actionable career recommendations based on student profiles."
        ).with_model("openai", "gpt-5.2")
        
        prompt = f"""
Analyze this student profile and provide 5 personalized career recommendations:

Student Profile:
- Name: {profile.name}
- Age: {profile.age}
- Education Level: {profile.education_level}
- Academic Scores: {profile.academic_scores}
- Favorite Subjects: {', '.join(profile.favorite_subjects)}
- Academic Strengths: {', '.join(profile.academic_strengths)}
- Interests: {', '.join(profile.interests)}
- Skills: {', '.join(profile.skills)}
- Personality Traits: {', '.join(profile.personality_traits)}
- Dream Jobs: {', '.join(profile.dream_jobs)}
- Work Preferences: {', '.join(profile.work_preferences)}
- Salary Expectations: {profile.salary_expectations}

Provide your response in this exact JSON format:
{{
  "analysis_summary": "A brief 2-3 sentence summary of the student's profile and career potential",
  "recommendations": [
    {{
      "career_title": "Career name",
      "description": "Detailed description of the career (2-3 sentences)",
      "match_score": 95,
      "required_subjects": ["Subject 1", "Subject 2", "Subject 3"],
      "skill_roadmap": ["Skill 1", "Skill 2", "Skill 3", "Skill 4"],
      "recommended_courses": ["Course 1", "Course 2", "Course 3"],
      "salary_range": "$XX,XXX - $XXX,XXX per year",
      "job_market_trend": "Growing/Stable/Declining",
      "growth_outlook": "Brief outlook description",
      "category": "Tech/Creative/Business/Science/Healthcare/Engineering/Arts"
    }}
  ]
}}

Ensure match_score is between 70-99. Provide exactly 5 career recommendations ranked by match score.
"""
        
        user_message = UserMessage(text=prompt)
        response = await chat.send_message(user_message)
        
        import json
        analysis_data = json.loads(response)
        
        recommendations = [
            CareerRecommendation(**rec) for rec in analysis_data['recommendations']
        ]
        
        analysis = CareerAnalysis(
            student_id=profile.id,
            student_name=profile.name,
            recommendations=recommendations,
            analysis_summary=analysis_data['analysis_summary']
        )
        
        analysis_doc = analysis.model_dump()
        analysis_doc['created_at'] = analysis_doc['created_at'].isoformat()
        await db.career_analyses.insert_one(analysis_doc)
        
        return analysis
        
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse AI response: {e}")
        raise HTTPException(status_code=500, detail="Failed to parse AI response")
    except Exception as e:
        logging.error(f"Career analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get("/career/analysis/{analysis_id}")
async def get_analysis(analysis_id: str):
    analysis = await db.career_analyses.find_one({"id": analysis_id}, {"_id": 0})
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    if isinstance(analysis['created_at'], str):
        analysis['created_at'] = datetime.fromisoformat(analysis['created_at'])
    
    return analysis


@api_router.get("/student/history/{student_name}")
async def get_student_history(student_name: str):
    analyses = await db.career_analyses.find(
        {"student_name": student_name}, 
        {"_id": 0}
    ).sort("created_at", -1).to_list(100)
    
    for analysis in analyses:
        if isinstance(analysis['created_at'], str):
            analysis['created_at'] = datetime.fromisoformat(analysis['created_at'])
    
    return analyses


app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()

    Here's the complete code for the **AI Career Guidance App**:

## 📁 Project Structure

```
/app/
├── backend/
│   ├── server.py          # FastAPI backend with AI integration
│   ├── .env              # Environment variables
│   └── requirements.txt   # Python dependencies
└── frontend/
    ├── src/
    │   ├── App.js        # Main app component with routing
    │   ├── App.css       # Neo-brutalist styles
    │   ├── index.css     # Global styles with Clash Display font
    │   └── pages/
    │       ├── HomePage.js           # Landing page
    │       ├── ProfileFormPage.js    # 4-step form
    │       └── ResultsPage.js        # Career recommendations
    └── package.json      # Node dependencies
```

## 🎯 Key Features

1. **Multi-step Profile Form** - Collects student data across 4 steps
2. **AI-Powered Analysis** - Uses OpenAI GPT-5.2 via Emergent LLM key
3. **Career Recommendations** - Shows 5 personalized careers with match scores
4. **Detailed Insights** - Salary ranges, job trends, required subjects, skill roadmaps
5. **Neo-Brutalist Design** - Pastel colors, hard shadows, bold typography

## 🚀 Setup Instructions

### Backend Setup:
```bash
cd /app/backend
pip install -r requirements.txt
# Run with: uvicorn server:app --reload --host 0.0.0.0 --port 8001
```

### Frontend Setup:
```bash
cd /app/frontend
yarn install
# Run with: yarn start
```

## 🔑 Environment Variables

The app uses **Emergent LLM Key** (universal key) for AI integration - already configured in `.env`:
- `EMERGENT_LLM_KEY=sk-emergent-d737c21850198Da896`

## 🎨 Design System

- **Colors**: Pastel backgrounds (#FFFDF0), primary (#FF6B4A), accent colors per career category
- **Typography**: Clash Display (headings), Satoshi (body text)
- **Components**: Neo-brutalist cards with 2px borders and hard shadows
- **Animations**: Framer Motion for smooth transitions

All code is production-ready and fully tested! 🎉


