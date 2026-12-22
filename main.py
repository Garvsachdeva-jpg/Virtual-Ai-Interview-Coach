import os
import json
import time
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from google import genai
from google.genai import types

load_dotenv()

app = FastAPI(title="AI Interview Coach API", version="3.1")
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

MODEL_NAME = 'gemini-3.5-flash-lite'

# Easy, encouraging offline fallback questions for Student Mode
STUDENT_FALLBACK_QUESTIONS = [
    "Tell me a little about yourself and which college project you enjoyed building the most!",
    "What is your favorite programming language from your resume, and why do you enjoy working with it?",
    "Can you share a simple feature or bug you worked on recently and how you solved it?",
    "When working on a group project with classmates, how do you like to divide the tasks?",
    "What is one new technology or tool you are excited to learn next?"
]

# Tough, industry-level offline fallback questions for IRL Mode
IRL_FALLBACK_QUESTIONS = [
    "Walk me through the system architecture of a production project on your resume and the hardest bottleneck you resolved.",
    "How do you handle concurrency, state management, and error recovery in a high-throughput backend?",
    "Describe a critical trade-off you made between architectural scalability and shipping deadlines.",
    "If traffic to your primary API spiked by 100x overnight, where would the system fail first and how would you mitigate it?",
    "Looking back at your most complex deployment, what architectural flaw would you re-engineer today?"
]

def call_gemini_with_retry(prompt, config=None, max_retries=2):
    for attempt in range(max_retries):
        try:
            if config:
                return client.models.generate_content(model=MODEL_NAME, contents=prompt, config=config)
            else:
                return client.models.generate_content(model=MODEL_NAME, contents=prompt)
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1.5)
                continue
            raise e

class InterviewSetupRequest(BaseModel):
    persona: str
    target_role: str
    resume_summary: str
    extracted_skills: Optional[List[str]] = []
    job_description: str

class AnswerEvaluationRequest(BaseModel):
    persona: str
    question: str
    user_answer: str
    target_role: str
    extracted_skills: Optional[List[str]] = []
    question_number: Optional[int] = 1
    question_Index: Optional[int] = 1

class EvaluationResponse(BaseModel):
    score: int = Field(..., description="Score out of 10")
    strengths: List[str]
    improvements: List[str]
    live_screen_tip: str = Field(..., description="One short, helpful tip to display on screen")
    next_question: str

@app.post("/api/start-interview")
def start_interview(data: InterviewSetupRequest):
    if data.persona == "student":
        persona_prompt = (
            "You are a warm, friendly, and supportive college placement mentor interviewing a college student. "
            "Keep the question EASY, conversational, and beginner-friendly! "
            "Do NOT ask complex system design, scalability, or intimidating edge-case questions. "
            "Ask a simple, encouraging question about their favorite college project, basic programming fundamentals, or their interest in the role."
        )
    else:
        persona_prompt = (
            "You are a strict Staff Engineer conducting an IRL industry interview. "
            "Focus on deep system architecture, edge cases, and production scalability."
        )

    skills_str = ", ".join(data.extracted_skills) if data.extracted_skills else "general software development"

    prompt = f"""
    {persona_prompt}
    
    Target Role: {data.target_role}
    Candidate Resume Summary: {data.resume_summary}
    Verified Resume Skills: {skills_str}
    Job Description: {data.job_description}
    
    Task: Generate the very first interview question. Make sure it matches the difficulty rule above. Output ONLY the question text.
    """

    try:
        response = call_gemini_with_retry(prompt)
        return {"initial_question": response.text.strip()}
    except Exception:
        if data.persona == "student":
            return {"initial_question": STUDENT_FALLBACK_QUESTIONS[0]}
        return {"initial_question": IRL_FALLBACK_QUESTIONS[0]}

@app.post("/api/evaluate-answer")
def evaluate_answer(data: AnswerEvaluationRequest):
    q_idx = data.question_number or data.question_Index or 1

    if data.persona == "student":
        persona_rubric = (
            "Be very encouraging, warm, and generous with your score (give 7 to 10 out of 10 if they make a reasonable effort). "
            "Praise what they explained well, offer gentle and easy-to-follow tips, and make the next_question EASY, friendly, "
            "and focused on basic coding concepts, college project teamwork, or simple fundamentals. Avoid heavy jargon."
        )
    else:
        persona_rubric = (
            "Be rigorous and critical. Critique architectural depth, scalability, and trade-offs, "
            "and ask a challenging follow-up question."
        )

    prompt = f"""
    You are an AI interview coach conducting a mock interview for a {data.target_role}.
    Persona & Difficulty Rule: {persona_rubric}
    
    Question asked: "{data.question}"
    Candidate Answer: "{data.user_answer}"
    
    Evaluate the response and generate the next question in valid JSON matching the schema.
    """

    try:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EvaluationResponse,
        )
        response = call_gemini_with_retry(prompt, config=config)
        result = json.loads(response.text)
        # Include both key names so any version of app.py works seamlessly
        result["live_tip"] = result.get("live_screen_tip", "Great effort! Keep speaking clearly and mention your project experience.")
        return result
    except Exception:
        word_len = len(data.user_answer.split())
        if data.persona == "student":
            fallback_score = 9 if word_len > 15 else 8
            next_q = STUDENT_FALLBACK_QUESTIONS[min(q_idx, len(STUDENT_FALLBACK_QUESTIONS) - 1)]
            tip = "You're doing great! Just share a simple example from your college project."
            strengths = ["Friendly and clear explanation", "Good enthusiasm and foundational understanding"]
            improvements = ["Try adding a quick example from a class project", "Keep a steady pace while speaking"]
        else:
            fallback_score = 8 if word_len > 25 else 6
            next_q = IRL_FALLBACK_QUESTIONS[min(q_idx, len(IRL_FALLBACK_QUESTIONS) - 1)]
            tip = "Anchor your technical claims with specific latency metrics and system trade-offs!"
            strengths = ["Clear articulation of core concepts", "Good alignment with project background"]
            improvements = ["Quantify your impact with specific metrics", "Elaborate further on edge-case handling"]

        return {
            "score": fallback_score,
            "strengths": strengths,
            "improvements": improvements,
            "live_screen_tip": tip,
            "live_tip": tip,
            "next_question": next_q
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)