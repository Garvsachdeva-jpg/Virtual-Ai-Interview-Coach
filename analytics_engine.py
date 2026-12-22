import re
import pdfplumber

FILLER_WORDS = ["um", "uh", "like", "you know", "basically", "actually", "literally", "sort of"]

COMMON_TECH_KEYWORDS = [
    "python", "javascript", "react", "node", "fastapi", "flask", "sql", "mongodb",
    "docker", "aws", "git", "opencv", "mediapipe", "tensorflow", "pytorch", "scikit-learn",
    "pandas", "numpy", "three.js", "webgl", "streamlit", "c++", "java", "html", "css", "rest api"
]

def extract_resume_data(pdf_file):
    """Extracts text and technical keywords from an uploaded PDF resume."""
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
    except Exception as e:
        return {"text": "", "raw_text": "", "skills": [], "error": str(e)}

    text_lower = text.lower()
    found_skills = [kw for kw in COMMON_TECH_KEYWORDS if re.search(r'\b' + re.escape(kw) + r'\b', text_lower)]
    
    clean_text = text.strip()[:1500]
    return {
        "text": clean_text,
        "raw_text": clean_text,
        "skills": found_skills
    }

def analyze_verbal_fluency(transcript: str, duration_seconds: float = 30.0):
    """Computes WPM cadence, filler word count, detected fillers, and verbal fluency score."""
    if not transcript.strip():
        return {
            "wpm": 0,
            "filler_count": 0,
            "detected_fillers": [],
            "fillers_per_min": 0.0,
            "verbal_score": 0
        }

    words = transcript.strip().split()
    word_count = len(words)
    minutes = max(duration_seconds / 60.0, 0.25)
    wpm = int(word_count / minutes)

    transcript_lower = transcript.lower()
    detected_fillers = []
    filler_count = 0

    for fw in FILLER_WORDS:
        matches = re.findall(r'\b' + re.escape(fw) + r'\b', transcript_lower)
        if matches:
            filler_count += len(matches)
            detected_fillers.append(f"'{fw}' x{len(matches)}")

    fillers_per_min = round(filler_count / minutes, 1)

    # Scoring heuristic (Ideal WPM: 110 - 160)
    wpm_penalty = 0
    if wpm < 90 or wpm > 180:
        wpm_penalty = 20
    elif wpm < 110 or wpm > 160:
        wpm_penalty = 10

    filler_penalty = min(filler_count * 5, 40)
    verbal_score = max(100 - wpm_penalty - filler_penalty, 20)

    return {
        "wpm": wpm,
        "filler_count": filler_count,
        "detected_fillers": detected_fillers,
        "fillers_per_min": fillers_per_min,
        "verbal_score": verbal_score
    }

def verify_resume_claims(transcript: str, resume_skills: list, llm_score: int = 7):
    """Checks how well the spoken answer incorporates claimed resume skills and scales technical depth."""
    transcript_lower = transcript.lower()
    matched = [skill for skill in resume_skills if skill.lower() in transcript_lower] if resume_skills else []
    
    # Combine LLM evaluation (out of 10 -> 0-100 scale) with a bonus for verified resume keywords
    base_llm_score = min(max(llm_score, 1), 10) * 10
    keyword_bonus = min(len(matched) * 5, 15)
    content_score = min(base_llm_score + keyword_bonus, 100)

    return {
        "matched_skills": matched,
        "content_score": content_score,
        "content_boost": content_score
    }

def compute_composite_score(visual_score: int, verbal_score: int, content_score: int):
    """Fuses Visual (30%), Verbal (30%), and Content Depth (40%) into a 0-100 score."""
    # Scale content_score if passed on a 1-10 scale
    tech_scaled = content_score * 10 if content_score <= 10 else content_score
    composite = int((visual_score * 0.30) + (verbal_score * 0.30) + (tech_scaled * 0.40))
    return min(max(composite, 0), 100)

# Class wrapper for backward compatibility
class AnalyticsEngine:
    def extract_resume_claims(self, pdf_file):
        return extract_resume_data(pdf_file)

    def analyze_verbal_fluency(self, transcript: str, duration_seconds: float = 30.0):
        return analyze_verbal_fluency(transcript, duration_seconds)

    def verify_content(self, transcript: str, resume_skills: list):
        return verify_resume_claims(transcript, resume_skills)

    def compute_composite_score(self, visual_score: int, verbal_score: int, llm_content_score: int):
        return compute_composite_score(visual_score, verbal_score, llm_content_score)