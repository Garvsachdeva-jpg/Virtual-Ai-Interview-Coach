import time
import json
import cv2
import numpy as np
import requests
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

from vision_engine import VisionAnalyzer
from analytics_engine import (
    extract_resume_data,
    analyze_verbal_fluency,
    verify_resume_claims,
    compute_composite_score
)

BACKEND_URL = "http://127.0.0.1:8000/api"
MAX_QUESTIONS = 5

st.set_page_config(page_title="AI Interview Coach", page_icon="🎙️", layout="wide")

# Initialize Vision Engine in cache so it stays fast
@st.cache_resource
def get_vision_analyzer():
    return VisionAnalyzer()

vision_analyzer = get_vision_analyzer()

# Custom Styling
st.markdown("""
    <style>
    .agent-card {
        background: linear-gradient(135deg, #161b22 0%, #1f2937 100%);
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #374151;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.25);
        margin-bottom: 16px;
    }
    .score-banner {
        background: linear-gradient(135deg, #065f46 0%, #047857 100%);
        padding: 18px;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 15px;
    }
    .pulsing-dot {
        height: 12px;
        width: 12px;
        background-color: #10b981;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 8px #10b981;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(0.95); }
        70% { transform: scale(1.15); }
        100% { transform: scale(0.95); }
    }
    </style>
""", unsafe_allow_html=True)

st.title("👁️ 🎙️ 📄 Multimodal AI Virtual Interview Coach")
st.caption("100% Privacy-First On-Device Vision & Verbal Telemetry · Resume-Grounded Verification · Transparent 0–100 Readiness Scoring")

# --- Session State Initialization ---
if "interview_started" not in st.session_state:
    st.session_state.interview_started = False
if "interview_complete" not in st.session_state:
    st.session_state.interview_complete = False
if "current_question" not in st.session_state:
    st.session_state.current_question = ""
if "question_number" not in st.session_state:
    st.session_state.question_number = 1
if "question_start_time" not in st.session_state:
    st.session_state.question_start_time = time.time()
if "history" not in st.session_state:
    st.session_state.history = []
if "timeline_events" not in st.session_state:
    st.session_state.timeline_events = []
if "extracted_skills" not in st.session_state:
    st.session_state.extracted_skills = ["python", "fastapi", "react", "opencv", "sql"]
if "latest_vision" not in st.session_state:
    st.session_state.latest_vision = {"status": "Ready", "gaze_ratio": 92, "pitch": 1.5, "yaw": -2.0, "roll": 0.0}
if "live_tip" not in st.session_state:
    st.session_state.live_tip = "Center your gaze on the camera, avoid filler words ('um', 'like'), and cite specific resume projects."

# --- Helper to build downloadable report ---
def generate_audit_report_text(persona, target_role, skills, history, timeline):
    avg_vis = int(np.mean([h["visual_score"] for h in history])) if history else 0
    avg_verb = int(np.mean([h["verbal_score"] for h in history])) if history else 0
    avg_cont = int(np.mean([h["content_score"] for h in history])) if history else 0
    overall = int(np.mean([h["composite_score"] for h in history])) if history else 0

    lines = [
        "=================================================================",
        "   MULTIMODAL AI VIRTUAL INTERVIEW COACH - OFFICIAL AUDIT REPORT ",
        "=================================================================",
        f"Session Timestamp : {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Coaching Persona  : {persona.upper()} MODE",
        f"Target Role       : {target_role}",
        f"Verified Skills   : {', '.join(skills)}",
        "-----------------------------------------------------------------",
        f"OVERALL READINESS SCORE : {overall} / 100",
        f"  - Visual Composure    : {avg_vis} / 100",
        f"  - Verbal Fluency      : {avg_verb} / 100",
        f"  - Technical Depth     : {avg_cont} / 100",
        "=================================================================\n",
        "QUESTION-BY-QUESTION BREAKDOWN:\n"
    ]
    for item in history:
        lines.append(f"Q{item['q_num']}: {item['question']}")
        lines.append(f"Candidate Answer: {item['answer']}")
        lines.append(f"Scores -> Composite: {item['composite_score']}/100 | Visual: {item['visual_score']} | Verbal: {item['verbal_score']} ({item['wpm']} WPM, {item['fillers_per_min']} fillers/min) | Technical: {item['content_score']}")
        lines.append(f"Resume Keywords Matched: {', '.join(item['matched_skills']) if item['matched_skills'] else 'None'}")
        lines.append(f"Strengths: {'; '.join(item['strengths'])}")
        lines.append(f"Improvements: {'; '.join(item['improvements'])}")
        lines.append("-" * 65)

    lines.append("\nTIMESTAMPED TELEMETRY TIMELINE:")
    for ev in timeline:
        lines.append(f"  * {ev}")

    return "\n".join(lines)

# --- Sidebar: Resume Ingestion & Setup ---
with st.sidebar:
    st.header("1️⃣ Resume Ingestion (PDF)")
    uploaded_pdf = st.file_uploader("Upload Candidate Resume (PDF)", type=["pdf"])
    
    if uploaded_pdf is not None:
        parsed = extract_resume_data(uploaded_pdf)
        if parsed.get("skills"):
            st.session_state.extracted_skills = parsed["skills"]
        resume_default_text = parsed["text"][:600] if parsed.get("text") else "B.Tech CSE candidate."
        st.success(f"Extracted {len(st.session_state.extracted_skills)} technical skills!")
    else:
        resume_default_text = "B.Tech CSE student skilled in Python, FastAPI, React, OpenCV, and SQL."

    st.write("**Verified Resume Keywords:**")
    st.caption(", ".join(st.session_state.extracted_skills) if st.session_state.extracted_skills else "None detected yet")

    st.divider()
    st.header("2️⃣ Interview Persona")
    persona = st.selectbox(
        "Select Coaching Mode",
        options=["student", "irl"],
        format_func=lambda x: "🎓 Student Mode (Friendly & Encouraging)" if x == "student" else "💼 IRL Professional (System Design & Depth)"
    )
    target_role = st.text_input("Target Role", value="Junior Full Stack Developer" if persona == "student" else "Senior Backend Engineer")
    resume_summary = st.text_area("Candidate Summary", value=resume_default_text, height=90)
    job_description = st.text_area("Target Job Description", value="Seeking an engineer skilled in scalable APIs, clean architecture, and problem solving.", height=80)

    start_btn = st.button("🚀 Start 5-Question Live Session", use_container_width=True, type="primary")

if start_btn:
    payload = {
        "persona": persona,
        "target_role": target_role,
        "resume_summary": resume_summary,
        "extracted_skills": st.session_state.extracted_skills,
        "job_description": job_description
    }
    try:
        res = requests.post(f"{BACKEND_URL}/start-interview", json=payload, timeout=15)
        if res.status_code == 200:
            st.session_state.interview_started = True
            st.session_state.interview_complete = False
            st.session_state.current_question = res.json()["initial_question"]
            st.session_state.question_number = 1
            st.session_state.question_start_time = time.time()
            st.session_state.history = []
            st.session_state.timeline_events = ["00:00 — Session initialized · Resume claims loaded"]
            st.rerun()
        else:
            st.error(f"Backend Error: {res.text}")
    except Exception as e:
        st.error(f"Could not connect to FastAPI on port 8000. Is uvicorn running? ({e})")

# --- Main Active Workspace ---
if st.session_state.interview_started:
    col_left, col_right = st.columns([1.25, 0.95], gap="large")

    with col_left:
        if not st.session_state.interview_complete:
            # Progress bar for the 5-question session
            st.progress((st.session_state.question_number - 1) / MAX_QUESTIONS, text=f"Question {st.session_state.question_number} of {MAX_QUESTIONS}")

            # Live Talking Agent Card
            st.markdown(f"""
                <div class="agent-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h4 style="margin:0;">🤖 AI Virtual Interviewer ({persona.upper()} MODE)</h4>
                        <div><span class="pulsing-dot"></span> <span style="font-size:0.85rem; color:#10b981;">LIVE VOICE ACTIVE</span></div>
                    </div>
                    <hr style="border-color:#374151; margin:12px 0;">
                    <p style="font-size:1.12rem; line-height:1.5; background:rgba(0,0,0,0.3); padding:14px; border-radius:8px; margin:0;">
                        "{st.session_state.current_question}"
                    </p>
                </div>
            """, unsafe_allow_html=True)

            # Live Screen Coaching Tip Banner
            st.info(f"💡 **Live Coaching Tip:** {st.session_state.live_tip}")

            # Browser TTS + Optional Voice Dictation Helper
            safe_q = st.session_state.current_question.replace('"', '\\"').replace("\n", " ")
            voice_html = f"""
            <div style="display:flex; gap:10px; align-items:center; font-family:sans-serif; margin-bottom:5px;">
                <button onclick="speakQ()" style="background:#2563eb; color:white; border:none; padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px;">
                    🔊 Replay AI Voice
                </button>
                <button id="micBtn" onclick="startDictation()" style="background:#059669; color:white; border:none; padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px;">
                    🎙️ Dictate with Microphone (Chrome/Edge)
                </button>
                <span id="micStatus" style="font-size:12px; color:#6b7280;"></span>
            </div>
            <textarea id="dictatedText" rows="2" style="width:100%; display:none; border-radius:6px; padding:6px; font-size:13px;" placeholder="Spoken words will appear here... Copy & paste below if needed."></textarea>
            <script>
                function speakQ() {{
                    if ('speechSynthesis' in window) {{
                        window.speechSynthesis.cancel();
                        var msg = new SpeechSynthesisUtterance("{safe_q}");
                        msg.rate = 1.0;
                        window.speechSynthesis.speak(msg);
                    }}
                }}
                speakQ();

                function startDictation() {{
                    var SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
                    if (!SpeechRecognition) {{
                        document.getElementById("micStatus").innerText = "Browser speech recognition not supported. Please type below.";
                        return;
                    }}
                    var recognition = new SpeechRecognition();
                    recognition.continuous = false;
                    recognition.interimResults = true;
                    recognition.lang = "en-US";
                    var box = document.getElementById("dictatedText");
                    box.style.display = "block";
                    document.getElementById("micStatus").innerText = "Listening... Speak now!";
                    recognition.onresult = function(event) {{
                        var transcript = "";
                        for (var i = 0; i < event.results.length; ++i) {{
                            transcript += event.results[i][0].transcript;
                        }}
                        box.value = transcript;
                    }};
                    recognition.onend = function() {{
                        document.getElementById("micStatus").innerText = "Done listening! Copy text into the answer box below.";
                    }};
                    recognition.start();
                }}
            </script>
            """
            components.html(voice_html, height=85)

            # Continuous Live Video Streaming Section (No Photo Snapshot Click Required!)
            with st.expander("📷 On-Device Continuous Live Webcam Feed (Real-Time Telemetry)", expanded=True):
                live_cam_active = st.checkbox("🔴 Enable Live Continuous Video Stream", value=False, help="Streams continuous video via OpenCV without clicking Take Photo. Uncheck briefly before clicking Submit Answer.")
                video_placeholder = st.empty()
                cam_caption = st.empty()
                if not live_cam_active:
                    v_curr = st.session_state.latest_vision
                    cam_caption.caption(f"Last Tracked Telemetry · Gaze Score: {v_curr.get('gaze_ratio', 92)}% · Yaw: {v_curr.get('yaw', -2.0)}° · Pitch: {v_curr.get('pitch', 1.5)}°")

            # Candidate Response Form
            with st.form(key="answer_form", clear_on_submit=True):
                user_answer = st.text_area("Your Spoken Transcript / Response:", height=125, placeholder="Speak or type your answer here...")
                submit_btn = st.form_submit_button("✅ Submit Answer & Run Multimodal Analysis", use_container_width=True, type="primary")

                if submit_btn and user_answer.strip():
                    elapsed = max(10.0, time.time() - st.session_state.question_start_time)
                    
                    # 1. Local Verbal Fluency Analysis
                    verbal_metrics = analyze_verbal_fluency(user_answer, elapsed)
                    
                    # 2. LLM Evaluation & Next Question
                    eval_payload = {
                        "persona": persona,
                        "question": st.session_state.current_question,
                        "user_answer": user_answer,
                        "target_role": target_role,
                        "extracted_skills": st.session_state.extracted_skills,
                        "question_number": st.session_state.question_number
                    }
                    with st.spinner("Fusing Visual, Verbal, and Resume Verification signals..."):
                        res = requests.post(f"{BACKEND_URL}/evaluate-answer", json=eval_payload, timeout=20)
                        llm_data = res.json()

                    # 3. Local Resume Verification & Composite 0-100 Score
                    content_metrics = verify_resume_claims(user_answer, st.session_state.extracted_skills, llm_data["score"])
                    vis_score = st.session_state.latest_vision.get("gaze_ratio", 88) or 80
                    composite_100 = compute_composite_score(vis_score, verbal_metrics["verbal_score"], content_metrics["content_score"])

                    # Log Timestamped Feedback Timeline Events
                    q_tag = f"Q{st.session_state.question_number}"
                    if vis_score >= 85:
                        st.session_state.timeline_events.append(f"{q_tag} — 👁️ Strong eye contact & centered head pose ({vis_score}%)")
                    else:
                        st.session_state.timeline_events.append(f"{q_tag} — ⚠️ Gaze drift detected ({vis_score}%)")

                    if verbal_metrics["filler_count"] > 0:
                        st.session_state.timeline_events.append(f"{q_tag} — 🎙️ Filler words flagged: {', '.join(verbal_metrics['detected_fillers'])} ({verbal_metrics['wpm']} WPM)")
                    else:
                        st.session_state.timeline_events.append(f"{q_tag} — 🎙️ Clean verbal cadence ({verbal_metrics['wpm']} WPM · 0 fillers)")

                    if content_metrics["matched_skills"]:
                        st.session_state.timeline_events.append(f"{q_tag} — 📄 Answer verified resume claims: {', '.join(content_metrics['matched_skills'])} ✓")

                    # Save Round History
                    st.session_state.history.append({
                        "q_num": st.session_state.question_number,
                        "question": st.session_state.current_question,
                        "answer": user_answer,
                        "visual_score": vis_score,
                        "verbal_score": verbal_metrics["verbal_score"],
                        "content_score": content_metrics["content_score"],
                        "composite_score": composite_100,
                        "wpm": verbal_metrics["wpm"],
                        "fillers_per_min": verbal_metrics["fillers_per_min"],
                        "matched_skills": content_metrics["matched_skills"],
                        "strengths": llm_data["strengths"],
                        "improvements": llm_data["improvements"]
                    })

                    st.session_state.live_tip = llm_data.get("live_screen_tip", st.session_state.live_tip)

                    if st.session_state.question_number >= MAX_QUESTIONS:
                        st.session_state.interview_complete = True
                    else:
                        st.session_state.question_number += 1
                        st.session_state.current_question = llm_data["next_question"]
                        st.session_state.question_start_time = time.time()
                    st.rerun()

        else:
            st.success("🎉 **5-Question Multimodal Interview Session Complete!** Download your official auditable readiness report below or review your scorecard on the right.")
            
            report_txt = generate_audit_report_text(
                persona,
                target_role,
                st.session_state.extracted_skills,
                st.session_state.history,
                st.session_state.timeline_events
            )
            report_json = json.dumps({
                "persona": persona,
                "target_role": target_role,
                "verified_skills": st.session_state.extracted_skills,
                "rounds": st.session_state.history,
                "timeline": st.session_state.timeline_events
            }, indent=2)

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="📥 Download Official Audit Report (.TXT)",
                    data=report_txt,
                    file_name="AI_Interview_Readiness_Report.txt",
                    mime="text/plain",
                    use_container_width=True,
                    type="primary"
                )
            with dl_col2:
                st.download_button(
                    label="📊 Export Raw Telemetry Data (.JSON)",
                    data=report_json,
                    file_name="AI_Interview_Telemetry.json",
                    mime="application/json",
                    use_container_width=True
                )

        # Detailed Round-by-Round Audit Breakdown
        if st.session_state.history:
            st.subheader("📋 Auditable Question-by-Question Breakdown")
            for item in reversed(st.session_state.history):
                with st.expander(f"Question {item['q_num']} — Readiness Score: {item['composite_score']}/100 (Visual: {item['visual_score']} | Verbal: {item['verbal_score']} | Content: {item['content_score']})"):
                    st.write(f"**Interviewer:** {item['question']}")
                    st.write(f"**Your Answer:** {item['answer']}")
                    if item["matched_skills"]:
                        st.success(f"**Verified Resume Keywords Used:** {', '.join(item['matched_skills'])}")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**✅ Strengths:**")
                        for s in item["strengths"]:
                            st.markdown(f"- {s}")
                    with c2:
                        st.markdown("**🔧 Areas to Improve:**")
                        for imp in item["improvements"]:
                            st.markdown(f"- {imp}")

    # --- Right Column: Real-Time Readiness Scorecard (Matches Slide 10) ---
    with col_right:
        st.subheader("📊 Real-Time Readiness Scorecard")
        
        vis = st.session_state.latest_vision
        if st.session_state.history:
            avg_vis = int(np.mean([h["visual_score"] for h in st.session_state.history]))
            avg_verb = int(np.mean([h["verbal_score"] for h in st.session_state.history]))
            avg_cont = int(np.mean([h["content_score"] for h in st.session_state.history]))
            overall_readiness = int(np.mean([h["composite_score"] for h in st.session_state.history]))
            latest_wpm = st.session_state.history[-1]["wpm"]
            latest_fillers = st.session_state.history[-1]["fillers_per_min"]
        else:
            avg_vis = vis.get("gaze_ratio", 92) or 90
            avg_verb = 85
            avg_cont = 80
            overall_readiness = compute_composite_score(avg_vis, avg_verb, avg_cont)
            latest_wpm = 128
            latest_fillers = 0.0

        # Composite Readiness Score Banner
        score_banner_placeholder = st.empty()
        score_banner_placeholder.markdown(f"""
            <div class="score-banner">
                <div style="font-size:0.9rem; text-transform:uppercase; letter-spacing:1px;">Composite Readiness Score</div>
                <div style="font-size:2.8rem; font-weight:800;">{overall_readiness} <span style="font-size:1.3rem; font-weight:400;">/ 100</span></div>
                <div style="font-size:0.85rem; opacity:0.9;">Pitch {vis['pitch']}° · Yaw {vis['yaw']}° · Roll {vis['roll']}°</div>
            </div>
        """, unsafe_allow_html=True)

        # 3 Key Telemetry Metrics (Dynamic Placeholders so Live Video updates them in real time!)
        m1, m2, m3 = st.columns(3)
        gaze_metric_spot = m1.empty()
        wpm_metric_spot = m2.empty()
        filler_metric_spot = m3.empty()

        gaze_metric_spot.metric("Gaze Centering", f"{vis.get('gaze_ratio', 92)}%")
        wpm_metric_spot.metric("Cadence (WPM)", f"{latest_wpm}")
        filler_metric_spot.metric("Fillers / min", f"{latest_fillers}")

        # Plotly Multimodal Radar Chart
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=[avg_vis, avg_verb, avg_cont, avg_vis],
            theta=['Visual Composure', 'Verbal Fluency', 'Technical Depth', 'Visual Composure'],
            fill='toself',
            fillcolor='rgba(16, 185, 129, 0.25)',
            line=dict(color='#10b981', width=2),
            name='Candidate Readiness'
        ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="#374151"),
                bgcolor="rgba(0,0,0,0)"
            ),
            showlegend=False,
            margin=dict(l=35, r=35, t=25, b=25),
            height=260,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#10b981", size=12)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Timestamped Feedback Timeline
        st.markdown("#### ⏱️ Timestamped Feedback Timeline")
        for ev in reversed(st.session_state.timeline_events[-6:]):
            st.markdown(f"- `{ev}`")

        # --- Continuous Live Webcam Processing Loop ---
        if not st.session_state.interview_complete and live_cam_active:
            cap = cv2.VideoCapture(0)
            while live_cam_active and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    video_placeholder.warning("Could not read webcam frame.")
                    break
                
                metrics = vision_analyzer.analyze_frame(frame)
                st.session_state.latest_vision = metrics

                if "face_box" in metrics:
                    x, y, w, h = metrics["face_box"]
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (16, 185, 129), 2)

                cv2.putText(
                    frame,
                    f"LIVE | Gaze: {metrics['gaze_ratio']}% | Yaw: {metrics['yaw']} deg | Pitch: {metrics['pitch']} deg",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (16, 185, 129),
                    2
                )

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb_frame, channels="RGB", width=420)
                
                # Live update right-hand scorecard metrics simultaneously
                gaze_metric_spot.metric("Gaze Centering", f"{metrics['gaze_ratio']}%")
                score_banner_placeholder.markdown(f"""
                    <div class="score-banner">
                        <div style="font-size:0.9rem; text-transform:uppercase; letter-spacing:1px;">Composite Readiness Score</div>
                        <div style="font-size:2.8rem; font-weight:800;">{overall_readiness} <span style="font-size:1.3rem; font-weight:400;">/ 100</span></div>
                        <div style="font-size:0.85rem; opacity:0.9;">Pitch {metrics['pitch']}° · Yaw {metrics['yaw']}° · Roll {metrics['roll']}°</div>
                    </div>
                """, unsafe_allow_html=True)

                time.sleep(0.04)
            cap.release()

else:
    st.info("👈 Upload a PDF Resume (or use the default profile) in the sidebar and click **Start 5-Question Live Session** to begin.")