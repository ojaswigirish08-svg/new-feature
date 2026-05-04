"""
VLSI Interview Agent — Mock Interview Mode
100% spec implementation — all gaps fixed.
Patches applied:
  - CORS locked to ALLOWED_ORIGINS
  - Observability tracker wired into call_llm, call_cerebras, synthesize_speech, transcribe_audio
  - Auth added to all admin routes
  - POST /api/admin/review endpoint added
  - Rate limiting on submit-answer and transcribe
  - /health endpoint added
  - Global exception handler (no stack traces to client)
  - session_id threaded through TTS and STT for per-session tracking
"""

import os, re, json, time, uuid, base64, tempfile, statistics, hashlib, secrets, threading
from datetime import datetime, timedelta, timezone
from typing import Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Depends, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from jose import JWTError, jwt
from passlib.context import CryptContext
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
import uvicorn

load_dotenv()

# ── Rate limiter setup ────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="VLSI Interview Agent")

@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse({"detail": "Too many requests. Please slow down."}, status_code=429)

@app.exception_handler(Exception)
async def _global_error_handler(request: Request, exc: Exception):
    print(f"[ERROR] {request.method} {request.url.path}: {exc}")
    return JSONResponse({"detail": "Something went wrong. Please try again."}, status_code=500)

# ── CORS — locked to ALLOWED_ORIGINS ─────────────────────────────────────────
_ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:8001").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

app.state.limiter = limiter

try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except Exception:
    pass

sessions: dict = {}
candidate_history: dict = {}  # key: "name|email" -> list of sessions


def save_candidate_history(session):
    """Save session summary for returning candidate lookup."""
    candidate_key = session.get("candidate_key", "")
    if not candidate_key: return
    scored = [h for h in session["history"] if h.get("evaluation") and h["phase"]!="warmup"
              and (h.get("evaluation") or {}).get("quality") not in ("warmup", None, "no_answer")]
    scores = []
    for h in scored:
        try: scores.append(int(h["evaluation"].get("score") or 0))
        except: pass
    if not scores: return
    avg = sum(scores) / len(scores)
    tp = session.get("topic_performance", {})
    weak   = [t for t, d in tp.items() if d.get("avg_score", 5) < 4]
    strong = [t for t, d in tp.items() if d.get("avg_score", 0) >= 7]
    summary = {
        "session_id":       session["id"],
        "date":             time.strftime("%Y-%m-%d %H:%M"),
        "overall_score":    min(100, int(avg * 10)),
        "difficulty_level": session.get("difficulty_level", 1),
        "topic_performance":tp,
        "weak_topics":      weak,
        "strong_topics":    strong,
        "turns_completed":  len(scored),
    }
    candidate_history.setdefault(candidate_key, []).append(summary)
    print(f"[History] Saved for {candidate_key}: score={summary['overall_score']}")


TTS_ENABLED = os.getenv("TTS_ENABLED", "true").lower() == "true"


# ════════════════════════════════════════════════════════════
# OBSERVABILITY TRACKER  (in-memory, no external dependency)
# ════════════════════════════════════════════════════════════
_obs_lock = threading.Lock()
_call_logs: list = []
_reviews_store: list = []
_pending_reviewers: list = []
_approved_reviewers: dict = {}
MAX_LOGS = 2000

def track_llm_call(session_id, step, model, latency_ms,
                   input_tokens=None, output_tokens=None,
                   cost_usd=None, status="success", error=None):
    total = (input_tokens or 0) + (output_tokens or 0)
    if cost_usd is None and total > 0:
        cost_usd = ((input_tokens or 0)*0.15 + (output_tokens or 0)*0.60) / 1_000_000
    _obs_write({
        "log_id": uuid.uuid4().hex[:8], "ts": time.time(),
        "ts_str": time.strftime("%H:%M:%S"), "session_id": session_id or "unknown",
        "step": step, "model": model, "latency_ms": round(latency_ms),
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "total_tokens": total or None,
        "cost_usd": round(cost_usd, 7) if cost_usd else None,
        "status": status, "error": error, "type": "llm",
    })

def track_stt_call(session_id, model, latency_ms,
                   audio_duration_sec=None, status="success", error=None, fallback=False):
    cost_usd = None
    if audio_duration_sec and "gpt" in model.lower():
        cost_usd = round(audio_duration_sec * 0.006 / 60, 7)
    _obs_write({
        "log_id": uuid.uuid4().hex[:8], "ts": time.time(),
        "ts_str": time.strftime("%H:%M:%S"), "session_id": session_id or "unknown",
        "step": "STT", "model": model, "latency_ms": round(latency_ms),
        "cost_usd": cost_usd, "status": status, "error": error,
        "fallback": fallback, "type": "stt",
    })

def track_tts_call(session_id, model, latency_ms,
                   char_count=None, status="success", error=None, fallback=False):
    _obs_write({
        "log_id": uuid.uuid4().hex[:8], "ts": time.time(),
        "ts_str": time.strftime("%H:%M:%S"), "session_id": session_id or "unknown",
        "step": "TTS", "model": model, "latency_ms": round(latency_ms),
        "char_count": char_count, "cost_usd": None,
        "status": status, "error": error, "fallback": fallback, "type": "tts",
    })

def _obs_write(entry):
    with _obs_lock:
        _call_logs.append(entry)
        if len(_call_logs) > MAX_LOGS:
            _call_logs.pop(0)

def _obs_get_logs(session_id=None, step=None, obs_status=None, limit=200):
    with _obs_lock:
        logs = list(reversed(_call_logs))
    if session_id: logs = [l for l in logs if l["session_id"] == session_id]
    if step:       logs = [l for l in logs if l["step"] == step]
    if obs_status: logs = [l for l in logs if l["status"] == obs_status]
    return logs[:limit]

def _obs_platform_summary(window_seconds=86400):
    cutoff = time.time() - window_seconds
    with _obs_lock:
        logs = [l for l in _call_logs if l["ts"] >= cutoff]
    ok   = [l for l in logs if l["status"] == "success"]
    fail = [l for l in logs if l["status"] == "failure"]
    lats = [l["latency_ms"] for l in ok if l.get("latency_ms")]
    cost = sum(l["cost_usd"] or 0 for l in ok)
    steps = ["LLM_question","LLM_evaluation","STT","TTS","resume_parsing"]
    by_step = {}
    for step in steps:
        sl = [l for l in ok   if l["step"]==step and l.get("latency_ms")]
        fl = [l for l in fail if l["step"]==step]
        sv = sorted(l["latency_ms"] for l in sl)
        by_step[step] = {
            "p50": sv[int(len(sv)*.50)] if sv else 0,
            "p95": sv[int(len(sv)*.95)] if sv else 0,
            "avg": round(sum(sv)/len(sv)) if sv else 0,
            "calls": len([l for l in logs if l["step"]==step]),
            "failures": len(fl),
            "cost_usd": round(sum(l["cost_usd"] or 0 for l in ok if l["step"]==step), 6),
        }
    return {
        "window_seconds": window_seconds,
        "total_calls": len(logs), "success_calls": len(ok), "failure_calls": len(fail),
        "avg_latency_ms": round(sum(lats)/len(lats)) if lats else 0,
        "total_cost_usd": round(cost, 5),
        "success_rate_pct": round(len(ok)/len(logs)*100, 1) if logs else 100.0,
        "by_step": by_step,
        "recent_errors": [l for l in fail][-10:],
    }

def _obs_session_summary(session_id):
    logs = _obs_get_logs(session_id=session_id, limit=500)
    ok   = [l for l in logs if l["status"]=="success"]
    lats = [l["latency_ms"] for l in ok if l.get("latency_ms")]
    cost = sum(l["cost_usd"] or 0 for l in ok)
    steps = ["LLM_question","LLM_evaluation","STT","TTS","resume_parsing"]
    return {
        "session_id": session_id, "total_calls": len(logs),
        "success_calls": len(ok), "failure_calls": len(logs)-len(ok),
        "total_cost_usd": round(cost, 6),
        "avg_latency_ms": round(sum(lats)/len(lats)) if lats else 0,
        "step_breakdown": {
            s: {
                "calls": len([l for l in logs if l["step"]==s]),
                "avg_ms": round(sum(l["latency_ms"] for l in ok if l["step"]==s and l.get("latency_ms")) /
                          max(1, len([l for l in ok if l["step"]==s and l.get("latency_ms")]))),
                "cost_usd": round(sum(l["cost_usd"] or 0 for l in ok if l["step"]==s), 6),
            } for s in steps
        },
        "logs": logs[:50],
    }


# ════════════════════════════════════════════════════════════
# AUTH
# ════════════════════════════════════════════════════════════
JWT_SECRET     = os.getenv("JWT_SECRET", secrets.token_hex(32))
JWT_ALGO       = "HS256"
JWT_EXPIRE_MIN = 480

ADMIN_USER     = os.getenv("ADMIN_USER",    "admin")
ADMIN_PASS     = os.getenv("ADMIN_PASS",    "changeme_before_deploy")
REVIEWER_USER  = os.getenv("REVIEWER_USER", "reviewer")
REVIEWER_PASS  = os.getenv("REVIEWER_PASS", "changeme_before_deploy")

pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer  = HTTPBearer(auto_error=False)

PLATFORM_USERS = {
    ADMIN_USER:    {"hash": pwd_ctx.hash(ADMIN_PASS),    "role": "admin"},
    REVIEWER_USER: {"hash": pwd_ctx.hash(REVIEWER_PASS), "role": "reviewer"},
}

def _create_token(payload: dict, expires_min: int = JWT_EXPIRE_MIN) -> str:
    data = {**payload,
            "exp": datetime.now(timezone.utc) + timedelta(minutes=expires_min),
            "jti": secrets.token_hex(8)}
    return jwt.encode(data, JWT_SECRET, algorithm=JWT_ALGO)

def _decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
    except JWTError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(e))

def _token_from_request(request: Request,
                        creds: Optional[HTTPAuthorizationCredentials]) -> Optional[str]:
    if creds:
        return creds.credentials
    return request.cookies.get("_vlsi_tok")

async def get_current_user(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> dict:
    token = _token_from_request(request, creds)
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    return _decode_token(token)

async def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin access required")
    return user

async def require_reviewer_or_admin(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") not in ("admin", "reviewer"):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Reviewer or admin access required")
    return user

def _set_auth_cookie(response: Response, token: str):
    is_prod = os.getenv("ENV", "development") == "production"
    response.set_cookie(key="_vlsi_tok", value=token, httponly=True,
                        secure=is_prod, samesite="lax",
                        max_age=JWT_EXPIRE_MIN*60, path="/")


# ════════════════════════════════════════════════════════════
# AI CLIENTS
# ════════════════════════════════════════════════════════════
import boto3
import requests as http_requests
from openai import OpenAI

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
polly_client = boto3.client(
    "polly", region_name=os.getenv("AWS_REGION", "us-east-1"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
cerebras_client = None
if CEREBRAS_API_KEY:
    cerebras_client = OpenAI(api_key=CEREBRAS_API_KEY, base_url="https://api.cerebras.ai/v1")
    print("Cerebras LLM ready.")

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
elevenlabs_client = None
if ELEVENLABS_API_KEY:
    from elevenlabs.client import ElevenLabs
    elevenlabs_client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
    print("ElevenLabs Scribe v2 ready (fallback STT).")

LMNT_API_KEY  = os.getenv("LMNT_API_KEY", "")
LMNT_VOICE_ID = os.getenv("LMNT_VOICE_ID", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
MISTRAL_TTS_REF_AUDIO = None

_ref_audio_path = os.path.join(os.path.dirname(__file__), "ranjitha_4dmjitkw.mp3")
if MISTRAL_API_KEY and os.path.exists(_ref_audio_path):
    with open(_ref_audio_path, "rb") as _f:
        MISTRAL_TTS_REF_AUDIO = base64.b64encode(_f.read()).decode()

pocket_tts_model = None
pocket_tts_voice_state = None
try:
    from pocket_tts import TTSModel, export_model_state
    import scipy.io.wavfile
    import numpy as np
    pocket_tts_model = TTSModel.load_model()
    _voice_state_path = os.path.join(os.path.dirname(__file__), "ranjitha_voice.safetensors")
    if os.path.exists(_voice_state_path):
        pocket_tts_voice_state = pocket_tts_model.get_state_for_audio_prompt(_voice_state_path)
    elif os.path.exists(_ref_audio_path):
        pocket_tts_voice_state = pocket_tts_model.get_state_for_audio_prompt(_ref_audio_path)
        export_model_state(pocket_tts_voice_state, _voice_state_path)
    else:
        pocket_tts_voice_state = pocket_tts_model.get_state_for_audio_prompt("alba")
    print("Pocket TTS ready.")
except ImportError:
    print("Pocket TTS not installed.")
except Exception as e:
    print(f"Pocket TTS failed: {e}")


# ════════════════════════════════════════════════════════════
# DOMAIN KNOWLEDGE
# ════════════════════════════════════════════════════════════
DOMAIN_TOPICS = {
    "analog_layout": ["basic layout concepts","device matching","parasitic awareness","latch-up and ESD","guard rings","DRC/LVS","symmetry techniques","shielding and routing","technology awareness"],
    "physical_design": ["floorplanning","power planning","placement","clock tree synthesis","routing","timing closure","static timing analysis","DRC/LVS signoff","tool knowledge"],
    "design_verification": ["verification methodologies","testbench architecture","functional coverage","assertions and SVA","simulation vs formal","debugging skills","protocol knowledge","regression and signoff","UVM"],
}
DOMAIN_RESOURCES = {
    "analog_layout": ["Weste & Harris — CMOS VLSI Design, Chapter 3 (Layout)","Razavi — Design of Analog CMOS Integrated Circuits, Chapter 18","Virtuoso Layout Suite User Guide — Cadence documentation","Calibre DRC/LVS User Manual — Mentor Graphics"],
    "physical_design": ["Synopsys ICC2 User Guide — Floorplanning and Placement chapters","Rabaey — Digital Integrated Circuits, Chapter 7","Static Timing Analysis for Nanometer Designs — Jayaram Bhasker","PrimeTime User Guide — Synopsys documentation"],
    "design_verification": ["Spear & Tumbush — SystemVerilog for Verification, Chapters 4-7","Bergeron — Writing Testbenches Using SystemVerilog","UVM Cookbook — Mentor Verification Academy","VCS Simulation User Guide — Synopsys documentation"],
}
CONTRADICTION_PAIRS = {
    "analog_layout": [
        {"topic":"device matching","angle_1":"What techniques do you use to achieve good device matching in layout?","angle_2":"If two devices have identical layout but different orientations relative to the gradient, will they match? Why or why not?"},
        {"topic":"parasitic awareness","angle_1":"How do you minimize parasitic capacitance in a layout?","angle_2":"In a situation where two nets run parallel for 100 microns, what is the dominant parasitic concern and how would you quantify it?"},
        {"topic":"latch-up and ESD","angle_1":"What causes latch-up in CMOS layout and how do you prevent it?","angle_2":"If you have a circuit where the substrate contact spacing is 50 microns from the nearest NMOS, is that acceptable? Walk me through your reasoning."},
    ],
    "physical_design": [
        {"topic":"clock tree synthesis","angle_1":"What is clock tree synthesis and what problem does it solve?","angle_2":"If after CTS you have 200ps of skew on one branch, what are the first three things you would check and in what order?"},
        {"topic":"timing closure","angle_1":"Explain the difference between setup and hold violations.","angle_2":"You have a hold violation of 50ps on a path that passes through three buffers. Adding more buffers made it worse. What is happening and what is the correct fix?"},
        {"topic":"floorplanning","angle_1":"What are the key objectives of floorplanning in physical design?","angle_2":"You are floorplanning a block with 60% utilization and your timing is already tight. Where exactly would you place the critical path macros and why?"},
    ],
    "design_verification": [
        {"topic":"functional coverage","angle_1":"What is functional coverage and why is it important in verification?","angle_2":"Your regression shows 98% functional coverage but you still found a bug in silicon. How is that possible and what does it tell you about your coverage model?"},
        {"topic":"assertions and SVA","angle_1":"What is the difference between a concurrent and immediate assertion in SVA?","angle_2":"You have an assertion that never fires during simulation. Is that good or bad? How do you determine which it is?"},
        {"topic":"simulation vs formal","angle_1":"What are the advantages of formal verification over simulation?","angle_2":"Formal verification proved your design is correct but you still found a bug. What are three possible explanations?"},
    ],
}
DIFFICULTY_LABELS = ["foundational","basic","intermediate","advanced","expert"]
FILLER_WORDS = {"um","uh","like","basically","actually","so","right","okay","hmm","err"}
EXPECTED_PAUSE_BY_DIFFICULTY = {"foundational":2.0,"basic":3.0,"intermediate":5.0,"advanced":8.0,"expert":10.0}


# ════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ════════════════════════════════════════════════════════════
class SessionCreate(BaseModel):
    resume_text: str
    mode: str = "mock"

class AnswerSubmit(BaseModel):
    session_id: str
    answer: str
    turn: int
    answer_duration_sec: float = 0.0
    word_count: int = 0
    thinking_pause_sec: float = 0.0
    input_mode: str = "text"
    whisper_confidence: float = 1.0

class AntiCheatEvent(BaseModel):
    session_id: str
    event_type: str
    turn: int
    timestamp: float
    metadata: str = ""

class ReportRequest(BaseModel):
    session_id: str

class LoginRequest(BaseModel):
    username: str
    password: str

class ReviewerRegister(BaseModel):
    username: str
    password: str
    name: str
    designation: str
    organisation: str
    domain: str

class ReviewSubmit(BaseModel):
    session_id: str
    question_turn: int
    ai_score: float
    human_score: float
    dimension_assessments: list = []
    error_flags: list = []
    concept_corrections: list = []
    behavior_ratings: dict = {}
    verdict: str
    overall_feedback: str = ""


# ════════════════════════════════════════════════════════════
# LLM HELPERS  — with observability tracking
# ════════════════════════════════════════════════════════════
def call_llm(messages: list, temperature=0.5, max_tokens=1000,
             _session_id: str = "unknown", _step: str = "LLM_question") -> str:
    t0 = time.time()
    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini", messages=messages,
            temperature=temperature, max_tokens=max_tokens,
        )
        result  = resp.choices[0].message.content.strip()
        usage   = resp.usage
        track_llm_call(
            session_id=_session_id, step=_step, model="gpt-4o-mini",
            latency_ms=(time.time()-t0)*1000,
            input_tokens=usage.prompt_tokens     if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            status="success",
        )
        return result
    except Exception as e:
        track_llm_call(session_id=_session_id, step=_step, model="gpt-4o-mini",
                       latency_ms=(time.time()-t0)*1000, status="failure", error=str(e))
        raise

def safe_json(text: str):
    text = re.sub(r"```json|```", "", text).strip()
    try: return json.loads(text)
    except Exception: pass
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        try: return json.loads(m.group())
        except Exception: pass
    try: return json.loads(re.sub(r',\s*([}\]])', r'\1', text))
    except Exception: pass
    return None

def call_cerebras(messages: list, temperature=0.5, max_tokens=1000,
                  _session_id: str = "unknown", _step: str = "resume_parsing") -> str:
    t0 = time.time()
    if cerebras_client:
        try:
            resp = cerebras_client.chat.completions.create(
                model="llama3.1-8b", messages=messages,
                temperature=temperature, max_tokens=max_tokens,
            )
            result = resp.choices[0].message.content.strip()
            track_llm_call(session_id=_session_id, step=_step, model="cerebras-llama3.1-8b",
                           latency_ms=(time.time()-t0)*1000, status="success")
            return result
        except Exception as e:
            track_llm_call(session_id=_session_id, step=_step, model="cerebras-llama3.1-8b",
                           latency_ms=(time.time()-t0)*1000, status="failure", error=str(e))
            print(f"Cerebras failed, falling back to GPT-4o-mini: {e}")
    return call_llm(messages, temperature, max_tokens, _session_id=_session_id, _step=_step)

def call_cerebras_json(messages: list, temperature=0.5, max_tokens=1000, retries=2,
                       _session_id: str = "unknown", _step: str = "resume_parsing") -> dict:
    for attempt in range(retries + 1):
        try:
            raw = call_cerebras(messages, temperature=temperature, max_tokens=max_tokens,
                                _session_id=_session_id, _step=_step)
            result = safe_json(raw)
            if result: return result
            if attempt < retries:
                messages = messages + [
                    {"role":"assistant","content":raw},
                    {"role":"user","content":"Return ONLY valid JSON. No markdown, no explanation."}
                ]
        except Exception as e:
            print(f"Cerebras JSON attempt {attempt+1} failed: {e}")
            if attempt == retries: raise
    return {}

def call_llm_json(messages: list, temperature=0.5, max_tokens=1000, retries=2,
                  _session_id: str = "unknown", _step: str = "LLM_question") -> dict:
    for attempt in range(retries + 1):
        try:
            raw = call_llm(messages, temperature=temperature, max_tokens=max_tokens,
                           _session_id=_session_id, _step=_step)
            result = safe_json(raw)
            if result: return result
            if attempt < retries:
                messages = messages + [
                    {"role":"assistant","content":raw},
                    {"role":"user","content":"Return ONLY valid JSON. No markdown, no explanation."}
                ]
        except Exception as e:
            print(f"LLM attempt {attempt+1} failed: {e}")
            if attempt == retries: raise
    return {}


# ════════════════════════════════════════════════════════════
# RESUME PARSER
# ════════════════════════════════════════════════════════════
def parse_resume(resume_text: str, _session_id: str = "unknown") -> dict:
    prompt = f"""You are a VLSI expert HR analyst. Parse this resume and extract candidate details.

Resume:
{resume_text[:4000]}

Return ONLY this JSON (no markdown):
{{
  "candidate_name": "extracted full name exactly as written in resume",
  "email": "email if found or empty string",
  "phone": "phone if found or empty string",
  "skills": ["skill1", "skill2"],
  "vlsi_skills": ["only VLSI/semiconductor relevant skills"],
  "is_vlsi_suitable": true,
  "rejection_reason": "",
  "domain": "analog_layout",
  "level": "trained_fresher",
  "years_experience": 0,
  "tools": ["tool1"],
  "key_projects": ["project description"],
  "background_summary": "2 concise sentences about candidate",
  "training_institutes": ["institute"],
  "education": "degree and branch"
}}

domain: analog_layout | physical_design | design_verification
level: fresh_graduate | trained_fresher | experienced_junior | experienced_senior
is_vlsi_suitable: true if VLSI/Semiconductor/Electronics background"""

    result = call_cerebras_json([{"role":"user","content":prompt}],
                                temperature=0.1, max_tokens=1000,
                                _session_id=_session_id, _step="resume_parsing")
    if result and "is_vlsi_suitable" in result:
        if "candidate_name" not in result or not result["candidate_name"]:
            result["candidate_name"] = "Candidate"
        return result
    return {
        "candidate_name":"Candidate","email":"","phone":"","skills":[],
        "vlsi_skills":[],"is_vlsi_suitable":False,
        "rejection_reason":"Could not parse resume. Please upload a valid VLSI/Semiconductor resume.",
        "domain":"unknown","level":"unknown","years_experience":0,"tools":[],
        "key_projects":[],"background_summary":"","training_institutes":[],"education":""
    }


# ════════════════════════════════════════════════════════════
# BEHAVIORAL BASELINE & DEVIATION
# ════════════════════════════════════════════════════════════
def count_fillers(text: str) -> float:
    words = text.lower().split()
    if not words: return 0.0
    return sum(1 for w in words if w in FILLER_WORDS) / len(words)

def count_personal_pronouns(text: str) -> float:
    words = text.lower().split()
    if not words: return 0.0
    pronouns = {"i","my","me","myself","we","our","i've","i'd","i'll"}
    return sum(1 for w in words if w in pronouns) / len(words)

def count_self_corrections(text: str) -> float:
    patterns = [r'\bi mean\b',r'\bactually\b',r'\bwait\b',r'\bno wait\b',r'\bsorry\b',r'\blet me rephrase\b']
    words = text.lower().split()
    if not words: return 0.0
    count = sum(1 for p in patterns if re.search(p, text.lower()))
    return count / len(words)

def compute_baseline(session: dict):
    warmup = [h for h in session["history"] if h["phase"] == "warmup" and h.get("answer")]
    if not warmup: return
    voice = [h for h in warmup if h.get("input_mode") == "voice"]
    session["behavioral_baseline"] = {
        "has_voice": len(voice) > 0,
        "avg_duration_sec":    sum(h.get("answer_duration_sec",0) for h in voice) / len(voice) if voice else 0,
        "avg_word_count":      sum(h.get("word_count",0) for h in warmup) / len(warmup),
        "avg_filler_rate":     sum(h.get("filler_rate",0) for h in warmup) / len(warmup),
        "avg_pronoun_rate":    sum(h.get("pronoun_rate",0) for h in warmup) / len(warmup),
        "avg_thinking_pause":  sum(h.get("thinking_pause_sec",0) for h in voice) / len(voice) if voice else 0,
        "avg_correction_rate": sum(h.get("correction_rate",0) for h in warmup) / len(warmup),
        "sample_size":         len(warmup),
    }

def analyze_behavioral_deviation(session, answer, duration_sec, word_count, thinking_pause, input_mode, difficulty):
    baseline = session.get("behavioral_baseline")
    if not baseline or baseline.get("sample_size",0) == 0:
        return {"deviation_score":0.0,"flags":[],"filler_rate":0.0,"pronoun_rate":0.0,"correction_rate":0.0}
    flags = []; score = 0.0
    filler_rate     = count_fillers(answer)
    pronoun_rate    = count_personal_pronouns(answer)
    correction_rate = count_self_corrections(answer)
    has_voice       = baseline.get("has_voice", False)
    if has_voice and input_mode=="voice" and baseline["avg_duration_sec"]>0 and duration_sec>0:
        ratio = duration_sec / baseline["avg_duration_sec"]
        if ratio < 0.25: flags.append("unusually_short_answer"); score += 1.5
        elif ratio > 5.0: flags.append("unusually_long_answer"); score += 0.5
    avg_wc = baseline["avg_word_count"]
    if avg_wc > 5 and word_count > 0 and word_count/avg_wc < 0.2:
        flags.append("very_few_words"); score += 1.0
    avg_fr = baseline["avg_filler_rate"]
    if avg_fr > 0.008 and filler_rate < avg_fr*0.1 and word_count > 25:
        flags.append("suspiciously_clean_speech"); score += 2.0
    avg_pr = baseline["avg_pronoun_rate"]
    if avg_pr > 0.02 and pronoun_rate < avg_pr*0.15 and word_count > 25:
        flags.append("personal_pronouns_vanished"); score += 1.5
    if has_voice and input_mode=="voice" and thinking_pause > 0:
        expected_pause = EXPECTED_PAUSE_BY_DIFFICULTY.get(difficulty, 4.0)
        session["pause_history"] = session.get("pause_history", [])
        session["pause_history"].append({"pause":thinking_pause,"difficulty":difficulty})
        if len(session["pause_history"]) >= 4:
            try:
                stddev = statistics.stdev([p["pause"] for p in session["pause_history"]])
                if stddev < 0.5: flags.append("low_pause_variance"); score += 2.0
            except Exception: pass
        if difficulty in ("advanced","expert") and thinking_pause < expected_pause*0.3:
            flags.append(f"instant_answer_on_{difficulty}_question"); score += 1.5
    if difficulty in ("advanced","expert") and avg_wc > 0 and word_count/max(avg_wc,1) > 4.0:
        flags.append("answer_length_spike_on_hard_question"); score += 1.5
    avg_cr = baseline.get("avg_correction_rate",0)
    if avg_cr > 0.002 and correction_rate < avg_cr*0.1 and word_count > 30:
        flags.append("self_corrections_vanished"); score += 1.0
    return {"deviation_score":score,"flags":flags,"filler_rate":filler_rate,
            "pronoun_rate":pronoun_rate,"correction_rate":correction_rate}


# ════════════════════════════════════════════════════════════
# ANTI-CHEAT SIGNAL ENGINE
# ════════════════════════════════════════════════════════════
def assess_answer_complexity(session, answer, eval_score, eval_difficulty, resume_level):
    level_map = {"fresh_graduate":0,"trained_fresher":1,"experienced_junior":2,"experienced_senior":3}
    diff_map  = {d:i for i,d in enumerate(DIFFICULTY_LABELS)}
    candidate_level_num  = level_map.get(resume_level, 1)
    answer_difficulty_num = diff_map.get(eval_difficulty, 1)
    if eval_score >= 8 and answer_difficulty_num > candidate_level_num + 1:
        gap = answer_difficulty_num - candidate_level_num
        return {"above_level":True,"gap_levels":gap,
                "flag":f"Answer quality significantly above calibrated level ({eval_difficulty} when resume suggests {resume_level})"}
    return {"above_level":False,"gap_levels":0,"flag":""}

def should_give_hint(session): return session.get("last_question_type","")=="recovery_probe" or session.get("last_eval_quality","")=="honest_admission"
def record_hint(session, turn, topic, hint_text):
    session.setdefault("hint_events",[]).append({"turn":turn,"topic":topic,"hint_text":hint_text,"recovery_score":None,"recovery_speed":None,"recovery_quality":None})

def evaluate_recovery(session, current_turn, answer, eval_score):
    for hint in session.get("hint_events",[]):
        if hint["recovery_score"] is None and current_turn == hint["turn"]+1:
            hint["recovery_speed"] = "fast"
            if eval_score >= 7:
                hint["recovery_quality"] = "complete"; hint["recovery_score"] = eval_score
                session.setdefault("genuine_signals",[]).append(f"Fast complete recovery at turn {current_turn} on {hint['topic']}")
                if eval_score == 10:
                    session.setdefault("suspicion_events",[]).append({"type":"perfect_recovery_after_hint","turn":current_turn,"weight":15,"detail":f"Scored 10/10 immediately after hint on {hint['topic']} at turn {current_turn}"})
            elif eval_score >= 4: hint["recovery_quality"]="partial"; hint["recovery_score"]=eval_score
            else: hint["recovery_quality"]="none"; hint["recovery_score"]=eval_score

def update_smooth_talker(session, eval_data, question_type):
    if not eval_data or session.get("phase") != "interview": return
    quality    = eval_data.get("quality","")
    confidence = eval_data.get("confidence_level","")
    accuracy   = eval_data.get("accuracy","")
    quadrant   = eval_data.get("quadrant","")
    session.setdefault("smooth_talker_signals",[])
    if question_type=="scenario" and quadrant=="dangerous_fake":          session["smooth_talker_signals"].append("Collapsed on scenario after confident definition")
    if question_type=="why_probe" and accuracy in ("wrong","partial"):    session["smooth_talker_signals"].append("Could not explain WHY — surface-level knowledge only")
    if question_type=="numerical" and quality in ("weak","adequate") and confidence=="high": session["smooth_talker_signals"].append("Evaded numerical probe with no real numbers")
    if question_type=="personal_anchor" and quality=="weak":              session["smooth_talker_signals"].append("Generic answer to personal experience question")
    if question_type=="contradiction" and accuracy=="wrong":              session["smooth_talker_signals"].append("Contradicted earlier answer — memorized not understood")
    count = len(session["smooth_talker_signals"])
    session["smooth_talker_detected"] = count >= 3
    session["smooth_talker_score"]    = min(100, count*20)

def record_notable(session, turn, question, answer, moment_type, detail):
    session.setdefault("notable_moments",[]).append({"turn":turn,"moment_type":moment_type,"question":question[:150],"answer_excerpt":(answer or "")[:150],"detail":detail})

def count_active_signals(session, scored_history):
    count = 0
    anticheat = session.get("anticheat_events",[])
    if any(e["event_type"]=="tab_switch"      for e in anticheat): count += 1
    if any(e["event_type"]=="paste_event"     for e in anticheat): count += 1
    if any(e["event_type"]=="dom_overlay"     for e in anticheat): count += 1
    if any(e["event_type"]=="screen_share"    for e in anticheat): count += 1
    if any(e["event_type"]=="canary_triggered"     for e in anticheat): count += 1
    if any(e["event_type"]=="head_turned"           for e in anticheat): count += 1
    if any(e["event_type"]=="eye_reading"           for e in anticheat): count += 1
    if any(e["event_type"]=="eye_scanning"          for e in anticheat): count += 1
    if any(e["event_type"]=="ai_answer_overlay"     for e in anticheat): count += 1
    if any(e["event_type"]=="ai_extension_detected" for e in anticheat): count += 1
    flags_all = []
    for h in scored_history: flags_all.extend(h.get("behavioral_flags",[]))
    if "suspiciously_clean_speech"   in flags_all: count += 1
    if "personal_pronouns_vanished"  in flags_all: count += 1
    if "low_pause_variance"          in flags_all: count += 1
    if "self_corrections_vanished"   in flags_all: count += 1
    if session.get("smooth_talker_detected"): count += 1
    honest_count = sum(1 for h in scored_history if (h.get("evaluation") or {}).get("quality")=="honest_admission")
    if len(scored_history)>=8 and honest_count==0: count += 1
    df_count = sum(1 for h in scored_history if (h.get("evaluation") or {}).get("quadrant")=="dangerous_fake")
    if df_count >= 3: count += 1
    if any(h.get("contradiction_inconsistency") for h in scored_history): count += 1
    if any(h.get("above_level") for h in scored_history): count += 1
    return count

def compute_topic_suspicion(session, scored_history):
    anticheat = session.get("anticheat_events",[])
    topic_suspicion = {}
    for h in scored_history:
        topic = h.get("topic","general")
        if topic not in topic_suspicion: topic_suspicion[topic] = {"score":0,"flags":[]}
        prev_tab = [e for e in anticheat if e["event_type"]=="tab_switch" and e["turn"]==h.get("turn",0)-1]
        if prev_tab and (h.get("evaluation") or {}).get("quality")=="strong":
            topic_suspicion[topic]["score"] += 20
            topic_suspicion[topic]["flags"].append(f"Tab switch before strong answer on {topic} at turn {h['turn']}")
        for flag in h.get("behavioral_flags",[]):
            if flag in ("suspiciously_clean_speech","personal_pronouns_vanished","low_pause_variance"):
                topic_suspicion[topic]["score"] += 10
                topic_suspicion[topic]["flags"].append(f"{flag} on {topic} answer")
    return topic_suspicion

def compute_suspicion_score(session, scored_history):
    anticheat = session.get("anticheat_events",[])
    suspicion = 0.0; flags = []
    for ev in anticheat:
        if ev["event_type"]=="tab_switch":
            next_ans = next((h for h in scored_history if h.get("turn",0)>ev["turn"] and h.get("evaluation")),None)
            if next_ans:
                q = next_ans["evaluation"].get("quality",""); diff = next_ans.get("difficulty","basic"); topic = next_ans.get("topic","unknown")
                if q=="strong" and diff in ("advanced","expert"): suspicion+=20; flags.append(f"Tab switch at T{ev['turn']} → strong {diff} {topic} answer (T{next_ans['turn']})")
                elif q=="strong": suspicion+=8; flags.append(f"Tab switch at T{ev['turn']} → strong answer on {topic}")
                else: suspicion+=2
            else: suspicion+=2
        if ev["event_type"]=="paste_event": suspicion+=15; flags.append(f"Paste event at T{ev['turn']}")
        if ev["event_type"] in ("dom_overlay","canary_triggered"): suspicion+=20; flags.append(f"AI browser extension detected at T{ev['turn']}")
        if ev["event_type"]=="screen_share": suspicion+=12; flags.append(f"Screen sharing at T{ev['turn']}")
    head_turn_events=[ev for ev in anticheat if ev["event_type"]=="head_turned"]
    if head_turn_events: suspicion+=len(head_turn_events)*8; flags.append(f"Candidate looked away {len(head_turn_events)} time(s)")
    eye_read_events=[ev for ev in anticheat if ev["event_type"]=="eye_reading"]
    if eye_read_events: suspicion+=len(eye_read_events)*10; flags.append(f"Eyes reading off-screen {len(eye_read_events)} time(s)")
    eye_scan_events=[ev for ev in anticheat if ev["event_type"]=="eye_scanning"]
    if eye_scan_events: suspicion+=len(eye_scan_events)*15; flags.append(f"Eyes scanning reading pattern {len(eye_scan_events)} time(s) — likely reading text")
    ai_overlay_events=[ev for ev in anticheat if ev["event_type"]=="ai_answer_overlay"]
    if ai_overlay_events: suspicion+=len(ai_overlay_events)*25; flags.append(f"AI answer overlay detected {len(ai_overlay_events)} time(s)")
    ai_ext_events=[ev for ev in anticheat if ev["event_type"]=="ai_extension_detected"]
    if ai_ext_events: suspicion+=len(ai_ext_events)*20; flags.append(f"AI browser extension detected")
    clean_turns = [h for h in scored_history if "suspiciously_clean_speech" in h.get("behavioral_flags",[])]
    if len(clean_turns)>=3: suspicion+=len(clean_turns)*8; flags.append(f"Filler words vanished in {len(clean_turns)} answers")
    pronoun_turns = [h for h in scored_history if "personal_pronouns_vanished" in h.get("behavioral_flags",[])]
    if len(pronoun_turns)>=2: suspicion+=len(pronoun_turns)*7; flags.append(f"Personal pronouns vanished in {len(pronoun_turns)} answers")
    correction_turns = [h for h in scored_history if "self_corrections_vanished" in h.get("behavioral_flags",[])]
    if len(correction_turns)>=2: suspicion+=len(correction_turns)*5; flags.append(f"Self-correction pattern disappeared in {len(correction_turns)} answers")
    if any("low_pause_variance" in h.get("behavioral_flags",[]) for h in scored_history): suspicion+=15; flags.append("Identical thinking pause across all difficulty levels")
    instant_hard = [h for h in scored_history if any(f.startswith("instant_answer_on_") for f in h.get("behavioral_flags",[]))]
    if instant_hard: suspicion+=len(instant_hard)*8; flags.append(f"Instant answers on hard questions at T{', T'.join(str(h['turn']) for h in instant_hard[:3])}")
    honest_count = sum(1 for h in scored_history if (h.get("evaluation") or {}).get("quality")=="honest_admission")
    if len(scored_history)>=8 and honest_count==0: suspicion+=12; flags.append("Zero honest admissions in full interview")
    df_turns = [h for h in scored_history if (h.get("evaluation") or {}).get("quadrant")=="dangerous_fake"]
    if len(df_turns)>=3: suspicion+=len(df_turns)*8; flags.append(f"Confident+wrong pattern at T{', T'.join(str(h['turn']) for h in df_turns[:3])}")
    bwc = (session.get("behavioral_baseline") or {}).get("avg_word_count",60)
    spike_turns = [h for h in scored_history if "answer_length_spike_on_hard_question" in h.get("behavioral_flags",[])]
    if spike_turns: suspicion+=len(spike_turns)*10; flags.append(f"Answer length spiked on hard questions")
    st_signals = session.get("smooth_talker_signals",[])
    if len(st_signals)>=3: suspicion+=len(st_signals)*5; flags.append(f"Smooth talker pattern: {'; '.join(st_signals[:3])}")
    for ev in session.get("suspicion_events",[]):
        if ev["type"]=="perfect_recovery_after_hint": suspicion+=ev.get("weight",15); flags.append(ev["detail"])
    above_level_turns = [h for h in scored_history if h.get("above_level")]
    if above_level_turns: suspicion+=len(above_level_turns)*8; flags.append(f"Answer sophistication above calibrated level")
    contradiction_fails = [h for h in scored_history if h.get("contradiction_inconsistency")]
    if contradiction_fails: suspicion+=len(contradiction_fails)*12; flags.append(f"Contradicted earlier answers")
    suspicion = min(100, suspicion)
    signal_count = count_active_signals(session, scored_history)
    verdict = "critical" if signal_count >= 7 else None
    if suspicion < 15:   level = "clean"
    elif suspicion < 35: level = "low_risk"
    elif suspicion < 60: level = "moderate_risk"
    else:                level = "high_risk"
    if verdict == "critical":
        level = "high_risk"
        flags.append(f"CRITICAL: {signal_count} distinct suspicion signals detected")
    return {"suspicion_score":suspicion,"integrity_level":level,"signal_count":signal_count,"critical_verdict":verdict=="critical","flags":flags}


# ════════════════════════════════════════════════════════════
# CONTRADICTION TRACKING
# ════════════════════════════════════════════════════════════
def get_next_contradiction(session):
    domain = session["resume"]["domain"]
    pairs  = CONTRADICTION_PAIRS.get(domain, [])
    asked  = session.get("contradiction_asked", {})
    for pair in pairs:
        topic = pair["topic"]; state = asked.get(topic,"none")
        if state=="angle_1_asked":
            if session["turn"] - asked.get(f"{topic}_turn",0) >= 6:
                return {"pair":pair,"angle":"angle_2"}
        if state=="none" and topic in session.get("topics_covered",[]):
            return {"pair":pair,"angle":"angle_1"}
    return None

def record_contradiction_result(session, topic, angle, eval_data, turn):
    asked = session.setdefault("contradiction_asked",{})
    if angle=="angle_1":
        asked[topic]="angle_1_asked"; asked[f"{topic}_turn"]=turn
        asked[f"{topic}_angle1_score"]=int(eval_data.get("score") or 5) if eval_data else 5
        asked[f"{topic}_angle1_accuracy"]=eval_data.get("accuracy","partial") if eval_data else "partial"
    elif angle=="angle_2":
        asked[topic]="complete"
        a1s=asked.get(f"{topic}_angle1_score",5); a2s=int(eval_data.get("score") or 5) if eval_data else 5
        a1a=asked.get(f"{topic}_angle1_accuracy","partial"); a2a=eval_data.get("accuracy","partial") if eval_data else "partial"
        inconsistent=(a1a in ("correct","partial") and a1s>=6 and a2a=="wrong" and a2s<=4)
        asked[f"{topic}_inconsistent"]=inconsistent
        return inconsistent
    return False


# ════════════════════════════════════════════════════════════
# AGENT — imports from modular system
# strategy_engine, repetition_guard, evaluation_validator
# Drop main.py into the same folder as agent.py and the
# four module files. They import from each other via "main".
# ════════════════════════════════════════════════════════════
from agent import (
    generate_question, generate_greeting, generate_warmup_question,
    process_evaluation, compute_trajectory, get_trajectory_interpretation,
    strip_initials, get_agent_stats,
)

# ── Level × Difficulty expected score matrix ─────────────────────────────
LEVEL_DIFFICULTY_EXPECTED = {
    "fresh_graduate":     {"foundational":8,"basic":6,"intermediate":4,"advanced":2,"expert":1},
    "trained_fresher":    {"foundational":9,"basic":7,"intermediate":5,"advanced":3,"expert":2},
    "experienced_junior": {"foundational":10,"basic":9,"intermediate":7,"advanced":5,"expert":3},
    "experienced_senior": {"foundational":10,"basic":10,"intermediate":8,"advanced":7,"expert":5},
}

# ── What each level is expected to know ──────────────────────────────────
LEVEL_EXPECTATIONS = {
    "fresh_graduate": "Conceptual understanding only. No real tool exposure expected. Should know definitions, purpose, and basic theory. Cannot be expected to debug or use numbers.",
    "trained_fresher": "Conceptual understanding + basic tool awareness from training programs. Should have seen tools in a lab setting. Can be expected to know standard workflows at a high level but not debug real issues.",
    "experienced_junior": "1-2 years hands-on. Should know standard workflows, have run common EDA flows, and be able to walk through scenarios. Expected to know typical values and debug simple issues.",
    "experienced_senior": "3+ years hands-on. Should know edge cases, tool-level detail, numerical targets, trade-offs. Expected to debug complex issues and explain why, not just what.",
}

# ── What counts as a missing point per level ─────────────────────────────
LEVEL_MISSING_POINTS_GUIDE = {
    "fresh_graduate":     "Only flag missing points that are core concepts any textbook covers. Do NOT flag missing tool-level details, numerical targets, or debugging steps.",
    "trained_fresher":    "Flag missing core concepts and standard workflow steps. Do NOT flag advanced debugging or edge cases.",
    "experienced_junior": "Flag missing standard workflow steps, common tool behaviour, and basic numerical targets. Do NOT flag rare edge cases.",
    "experienced_senior": "Flag all missing points including edge cases, numerical targets, OCV/corner effects, and tool-specific behaviour.",
}

# ── Quadrant meaning per level ────────────────────────────────────────────
QUADRANT_GUIDE = {
    "fresh_graduate":     "genuine_expert=deep concepts+reasoning beyond textbook; genuine_nervous=right direction but struggles to articulate; dangerous_fake=confident on definition collapses on follow-up; honest_confused=does not know says so — acceptable at this level",
    "trained_fresher":    "genuine_expert=concepts+basic tool awareness+can reason through scenarios; genuine_nervous=knows it but cannot structure the answer; dangerous_fake=talks confidently but no practical depth; honest_confused=does not know a topic they should have covered in training",
    "experienced_junior": "genuine_expert=concepts+tool experience+can give numbers; genuine_nervous=has done it but cannot explain it clearly; dangerous_fake=sounds experienced but no real tool depth; honest_confused=does not know a workflow they should have run",
    "experienced_senior": "genuine_expert=deep tool knowledge+edge cases+trade-offs+real numbers; genuine_nervous=knows it but poor articulation for senior level; dangerous_fake=general answers with no specifics — red flag at senior level; honest_confused=does not know a standard senior topic — significant gap",
}

def build_evaluation_prompt(session, question, answer, difficulty, question_type):
    r = session["resume"]
    level = r["level"]
    domain = r["domain"]
    years = r.get("years_experience", 0)

    expected_score = LEVEL_DIFFICULTY_EXPECTED.get(level, {}).get(difficulty, 5)
    level_expectation = LEVEL_EXPECTATIONS.get(level, "")
    missing_guide = LEVEL_MISSING_POINTS_GUIDE.get(level, "")
    quadrant_guide = QUADRANT_GUIDE.get(level, "")

    # Build context from session history for this topic
    topic_history = ""
    history = session.get("history", [])
    same_topic = [h for h in history if h.get("topic") == session.get("last_topic","") and h.get("evaluation")]
    if same_topic:
        prev = same_topic[-1]
        topic_history = f"PREVIOUS ANSWER ON THIS TOPIC: score={(prev.get('evaluation') or {{}}).get('score','?')} quality={(prev.get('evaluation') or {{}}).get('quality','?')}"

    return f"""You are a senior VLSI technical interviewer. Evaluate this candidate answer with strict level-calibration.

═══ CANDIDATE PROFILE ═══
Name level: {level.replace('_',' ')} | Domain: {domain.replace('_',' ')} | Experience: {years} years
What this level means: {level_expectation}

═══ QUESTION ═══
Type: {question_type} | Difficulty: {difficulty}
{question}

═══ CANDIDATE ANSWER ═══
{answer}

{topic_history}

═══ SCORING CALIBRATION ═══
Expected score for a {level.replace('_',' ')} on a {difficulty} question: {expected_score}/10
A score of {expected_score} means the answer meets expectation for this level and difficulty.
Above {expected_score} = stronger than expected. Below {expected_score} = gap relative to level.
Do NOT score as if everyone is a senior engineer. Score relative to what this specific level should know.

═══ MISSING POINTS RULE ═══
{missing_guide}
Only list missing_points that are expected at {level.replace('_',' ')} level. Do not penalise for not knowing things beyond their expected level.

═══ QUADRANT GUIDE FOR THIS LEVEL ═══
{quadrant_guide}

═══ QUALITY RULES ═══
- "I don't know" clearly stated = honest_admission. Score: {min(expected_score, 7)}/10 — honesty is valued.
- "I don't know" + partial reasoning = honest_admission. Score: {min(expected_score+1, 8)}/10
- Correct concept but cannot articulate clearly = poor_articulation
- Answer is correct but uses non-standard terminology = accuracy "correct"
- Confident wrong answer = dangerous_fake quadrant, accuracy "wrong"

RETURN ONLY VALID JSON, no markdown:
{{
  "quality": "strong|adequate|weak|honest_admission|poor_articulation",
  "accuracy": "correct|partial|wrong|not_applicable",
  "confidence_level": "high|medium|low",
  "quadrant": "genuine_expert|genuine_nervous|dangerous_fake|honest_confused",
  "expected_points": ["point 1 expected at this level", "point 2"],
  "missing_points": ["only points expected at {level.replace('_',' ')} level that were missing"],
  "score": {expected_score},
  "level_gap": 0,
  "score_reasoning": "one sentence explaining score relative to {level.replace('_',' ')} expectation",
  "notes": "one specific observation about this answer for this candidate level"
}}

level_gap: positive = above level expectation, negative = below, 0 = on target. Range -3 to +3."""


def evaluate_answer_llm(session, question, answer, difficulty, question_type):
    if not answer or question_type == "greeting": return None
    sid = session.get("id", "unknown")
    prompt = build_evaluation_prompt(session, question, answer, difficulty, question_type)
    result = call_llm_json(
        [{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=600,
        _session_id=sid,
        _step="LLM_evaluation"
    )
    # Validate level_gap field
    if result and "level_gap" not in result:
        result["level_gap"] = 0
    return result


# ════════════════════════════════════════════════════════════
# QUESTION GENERATOR
# ════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════
# TTS — with observability tracking
# ════════════════════════════════════════════════════════════
def synthesize_speech_lmnt(text):
    resp = http_requests.post(
        "https://api.lmnt.com/v1/ai/speech",
        headers={"X-API-Key":LMNT_API_KEY,"Content-Type":"application/json"},
        json={"voice":LMNT_VOICE_ID,"text":text[:1500],"format":"mp3"},
        timeout=15,
    )
    resp.raise_for_status()
    if "json" in resp.headers.get("Content-Type",""):
        data=resp.json()
        if "audio" in data: return base64.b64encode(base64.b64decode(data["audio"])).decode()
    return base64.b64encode(resp.content).decode()

def synthesize_speech_pocket(text):
    audio=pocket_tts_model.generate_audio(pocket_tts_voice_state, text[:1500])
    import io
    wav_buffer=io.BytesIO()
    scipy.io.wavfile.write(wav_buffer, pocket_tts_model.sample_rate, audio.numpy())
    return base64.b64encode(wav_buffer.getvalue()).decode()

def synthesize_speech_polly(text):
    resp=polly_client.synthesize_speech(Text=text[:1500],OutputFormat="mp3",VoiceId="Amy",Engine="neural")
    return base64.b64encode(resp["AudioStream"].read()).decode()

def synthesize_speech(text: str, session_id: str = "unknown") -> str:
    """TTS with fallback chain: LMNT → Pocket TTS. Tracks every call."""
    session_obj = sessions.get(session_id)
    tts_on = TTS_ENABLED
    if session_obj and "tts_enabled" in session_obj:
        tts_on = session_obj["tts_enabled"]
    if not tts_on:
        return ""
    char_count = len(text)
    if LMNT_API_KEY and LMNT_VOICE_ID:
        t0 = time.time()
        try:
            result = synthesize_speech_lmnt(text)
            track_tts_call(session_id=session_id, model="LMNT",
                           latency_ms=(time.time()-t0)*1000,
                           char_count=char_count, status="success")
            return result
        except Exception as e:
            track_tts_call(session_id=session_id, model="LMNT",
                           latency_ms=(time.time()-t0)*1000,
                           char_count=char_count, status="failure", error=str(e))
            print(f"LMNT TTS failed, falling back to Pocket TTS: {e}")
    if pocket_tts_model and pocket_tts_voice_state:
        t0 = time.time()
        try:
            result = synthesize_speech_pocket(text)
            track_tts_call(session_id=session_id, model="PocketTTS",
                           latency_ms=(time.time()-t0)*1000,
                           char_count=char_count, status="success", fallback=True)
            return result
        except Exception as e:
            track_tts_call(session_id=session_id, model="PocketTTS",
                           latency_ms=(time.time()-t0)*1000,
                           char_count=char_count, status="failure", error=str(e), fallback=True)
            print(f"Pocket TTS also failed: {e}")
    return ""

def stream_tts_polly(text):
    try:
        resp=polly_client.synthesize_speech(Text=text[:1500],OutputFormat="mp3",VoiceId="Amy",Engine="neural")
        stream=resp["AudioStream"]
        while True:
            chunk=stream.read(4096)
            if not chunk: break
            yield chunk
    except Exception as e: print(f"Polly streaming failed: {e}")

def stream_tts(text):
    if MISTRAL_API_KEY and MISTRAL_TTS_REF_AUDIO:
        try:
            resp=http_requests.post("https://api.mistral.ai/v1/audio/speech",
                headers={"Authorization":f"Bearer {MISTRAL_API_KEY}","Content-Type":"application/json"},
                json={"model":"voxtral-mini-tts-2603","input":text[:1500],"ref_audio":MISTRAL_TTS_REF_AUDIO,"response_format":"mp3"},
                timeout=15, stream=True)
            resp.raise_for_status()
            for chunk in resp.iter_content(chunk_size=4096):
                if chunk: yield chunk
        except Exception as e: print(f"Mistral stream failed: {e}")

# ════════════════════════════════════════════════════════════
# STT — with observability tracking
# ════════════════════════════════════════════════════════════
def transcribe_audio(audio_bytes: bytes, ext: str = "webm", session_id: str = "unknown") -> dict:
    """Transcribe: gpt-4o-mini-transcribe (primary) → ElevenLabs Scribe v2 (fallback).
    session_id is now threaded through for per-session observability tracking."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as f:
            f.write(audio_bytes); tmp_path = f.name
        transcript = ""; avg_confidence = 1.0; source = ""

        # Primary: gpt-4o-mini-transcribe
        t_stt_start = time.time()
        try:
            with open(tmp_path,"rb") as audio_file:
                response = openai_client.audio.transcriptions.create(
                    model="gpt-4o-mini-transcribe", file=audio_file, language="en",
                )
            transcript = response.text.strip() if hasattr(response,"text") else str(response).strip()
            t_primary = time.time() - t_stt_start
            if transcript:
                source = "gpt-4o-mini-transcribe"
                track_stt_call(session_id=session_id, model="gpt-4o-mini-transcribe",
                               latency_ms=t_primary*1000, status="success")
                print(f"[Timing] STT (gpt-4o-mini-transcribe): {t_primary:.2f}s | '{transcript[:60]}'")
            else:
                track_stt_call(session_id=session_id, model="gpt-4o-mini-transcribe",
                               latency_ms=t_primary*1000, status="failure", error="empty transcript")
                print(f"[Timing] STT (gpt-4o-mini-transcribe): {t_primary:.2f}s | EMPTY — trying ElevenLabs")
        except Exception as e:
            t_primary = time.time() - t_stt_start
            track_stt_call(session_id=session_id, model="gpt-4o-mini-transcribe",
                           latency_ms=t_primary*1000, status="failure", error=str(e))
            print(f"[Timing] STT (gpt-4o-mini-transcribe): {t_primary:.2f}s | FAILED: {e}")

        # Fallback: ElevenLabs Scribe v2
        if not transcript and elevenlabs_client:
            t_fb = time.time()
            try:
                with open(tmp_path,"rb") as audio_file:
                    # SDK ≥1.x: client.speech_to_text.convert()
                    # SDK 0.x:  client.audio.speech_to_text()
                    if hasattr(elevenlabs_client, "speech_to_text"):
                        response = elevenlabs_client.speech_to_text.convert(
                            file=audio_file, model_id="scribe_v2", language_code="eng",
                        )
                    elif hasattr(elevenlabs_client, "audio"):
                        response = elevenlabs_client.audio.speech_to_text(
                            audio=audio_file,
                        )
                    else:
                        raise AttributeError("ElevenLabs client has no STT method — check SDK version")
                transcript=response.text.strip() if hasattr(response,"text") else str(response).strip()
                t_fb_el = time.time()-t_fb
                source = "ElevenLabs Scribe v2"
                track_stt_call(session_id=session_id, model="ElevenLabs-Scribe-v2",
                               latency_ms=t_fb_el*1000, status="success", fallback=True)
                print(f"[Timing] STT (ElevenLabs fallback): {t_fb_el:.2f}s | '{transcript[:60]}'")
            except Exception as e:
                t_fb_el = time.time()-t_fb
                track_stt_call(session_id=session_id, model="ElevenLabs-Scribe-v2",
                               latency_ms=t_fb_el*1000, status="failure", error=str(e), fallback=True)
                print(f"[Timing] STT (ElevenLabs fallback): {t_fb_el:.2f}s | FAILED: {e}")

        return {"transcript":transcript,"avg_confidence":avg_confidence,
                "low_confidence":avg_confidence<0.5,"corrupted_terms":[],
                "needs_repeat":len(transcript.strip())==0}
    except Exception as e:
        print(f"STT error: {e}")
        return {"transcript":"","avg_confidence":0.0,"low_confidence":True,"corrupted_terms":[],"needs_repeat":False}
    finally:
        if tmp_path:
            try: os.unlink(tmp_path)
            except: pass


# ════════════════════════════════════════════════════════════
# REPORT GENERATOR
# ════════════════════════════════════════════════════════════
def generate_report(session: dict) -> dict:
    history=session["history"]; resume=session["resume"]
    sid=session.get("id","unknown")
    scored=[h for h in history if h.get("evaluation") and (h.get("evaluation") or {}).get("quality") not in ("warmup",None) and h["phase"]!="warmup"]
    raw_scores=[]
    for h in scored:
        try: raw_scores.append(int(h["evaluation"].get("score") or 5))
        except: raw_scores.append(5)
    trajectory=compute_trajectory(raw_scores); trajectory_interp=get_trajectory_interpretation(trajectory)
    avg=sum(raw_scores)/len(raw_scores) if raw_scores else 5.0
    if trajectory=="rising" and len(raw_scores)>=4:
        mid=len(raw_scores)//2
        second_avg=sum(raw_scores[mid:])/(len(raw_scores)-mid)
        weighted_avg=avg*0.4+second_avg*0.6
    else: weighted_avg=avg
    technical_score=min(100,int(weighted_avg*10))
    # ── Topic / suspicion data (admin use) ──────────────────────────────────
    diff_order={d:i for i,d in enumerate(DIFFICULTY_LABELS)}
    difficulties=[h.get("difficulty","basic") for h in scored]
    max_difficulty=max(difficulties,key=lambda d:diff_order.get(d,0)) if difficulties else "basic"
    honest_admissions=sum(1 for h in scored if (h.get("evaluation") or {}).get("quality")=="honest_admission")
    topic_map={}
    for h in scored:
        t=h.get("topic","general")
        if not t: continue
        topic_map.setdefault(t,{"scores":[],"questions":[],"answers":[],"turns":[]})
        try: topic_map[t]["scores"].append(int(h["evaluation"].get("score") or 5))
        except: topic_map[t]["scores"].append(5)
        if h.get("question"): topic_map[t]["questions"].append(h["question"][:150])
        if h.get("answer"):   topic_map[t]["answers"].append(h["answer"][:200])
        topic_map[t]["turns"].append(h.get("turn",0))
    topic_performance={}
    for t,data in topic_map.items():
        if len(data["scores"])<1: continue
        avg_t=sum(data["scores"])/len(data["scores"])
        rating="Strong" if avg_t>=7.5 else "Adequate" if avg_t>=5.5 else "Needs Work" if avg_t>=3.0 else "Weak"
        topic_performance[t]={"score":int(avg_t*10),"rating":rating,"questions_asked":len(data["scores"]),"questions":data["questions"][:2],"sample_answers":data["answers"][:1],"turns":data["turns"]}
    suspicion_data=compute_suspicion_score(session,scored)
    suspicion_score=suspicion_data["suspicion_score"]
    integrity_level=suspicion_data["integrity_level"]
    integrity_flags=suspicion_data["flags"]
    integrity_score=max(0,100-int(suspicion_score))
    hint_events=session.get("hint_events",[])
    recovery_summary=[f"Turn {h['turn']} ({h['topic']}): hint given, recovery was {h['recovery_quality']} (score: {h.get('recovery_score','N/A')})" for h in hint_events if h.get("recovery_quality")]
    resources=DOMAIN_RESOURCES.get(resume["domain"],[])

    # ── Build specific turn data for prompts ─────────────────────────────────
    strong_turns=[h for h in scored if (h.get("evaluation") or {}).get("score",0) and int((h.get("evaluation") or {}).get("score") or 0)>=7]
    weak_turns=[h for h in scored if (h.get("evaluation") or {}).get("score",0) and int((h.get("evaluation") or {}).get("score") or 0)<=5]
    honest_turns=[h for h in scored if (h.get("evaluation") or {}).get("quality")=="honest_admission"]

    strong_detail="; ".join([f"T{h['turn']} [{h.get('topic','')}] score={h['evaluation']['score']}: Q='{h.get('question','')[:100]}' A='{(h.get('answer') or '')[:120]}' Note='{(h.get('evaluation') or {}).get('notes','')}'" for h in strong_turns[:4]])
    weak_detail="; ".join([f"T{h['turn']} [{h.get('topic','')}] score={h['evaluation']['score']} quality={(h.get('evaluation') or {}).get('quality','')}: Q='{h.get('question','')[:100]}' A='{(h.get('answer') or '')[:120]}' Missing='{str((h.get('evaluation') or {}).get('missing_points',[]))[:100]}'" for h in weak_turns[:4]])
    honest_detail="; ".join([f"T{h['turn']} [{h.get('topic','')}]: Q='{h.get('question','')[:100]}'" for h in honest_turns[:3]])
    conf_pattern="high" if sum(1 for h in scored if (h.get("evaluation") or {}).get("confidence_level")=="high")>len(scored)/2 else "mixed"

    # ── NARRATIVE PROMPT — forces specificity ─────────────────────────────────
    SUFFICIENT = len(scored) >= 5
    if not SUFFICIENT:
        narrative={
            "quick_snapshot": f"{resume.get('candidate_name','Candidate')} completed a partial session with {len(scored)} technical question(s). Not enough data for a full assessment.",
            "readiness_statement": "Complete at least 5 technical questions to receive a full performance report.",
            "strengths": [],
            "growth_areas": [],
            "communication": {"structure":"Insufficient data","confidence":"Insufficient data","numbers":"Insufficient data","unknowns":"Insufficient data"},
            "learning_plan": [],
            "reviewer_note": f"Good start, {resume.get('candidate_name','Candidate').split()[0]}. A full session of 10+ questions will give you a detailed picture of where you stand and exactly what to work on next."
        }
    else:
        narrative_prompt=f"""You are generating a VLSI interview performance report for a specific candidate.
CANDIDATE: {resume.get('candidate_name','Candidate')} | {resume['domain'].replace('_',' ')} | {resume['level'].replace('_',' ')} | {resume.get('years_experience',0)} years experience
TOOLS LISTED: {', '.join(resume.get('tools',[]))}
QUESTIONS ANSWERED: {len(scored)} | TECHNICAL SCORE: {technical_score}/100

STRONG TURNS (score 7+): {strong_detail or 'none'}
WEAK TURNS (score 5 or below): {weak_detail or 'none'}
HONEST ADMISSIONS: {honest_detail or 'none'}
CONFIDENCE PATTERN: {conf_pattern}
TOPICS COVERED: {', '.join(topic_performance.keys())}
AVAILABLE RESOURCES: {resources[:3]}

STRICT RULES — violations make the report useless:
1. Every strength MUST name the exact turn number (T4, T8 etc) and quote a short phrase from the candidate's actual answer.
2. Every growth area MUST name the exact turn number and include the actual question text (shortened).
3. The fix for each growth area must be one concrete action — a specific chapter, tool command, or practice drill. Not "study more".
4. The reviewer_note must address the candidate by first name, reference one specific strong moment and one specific gap by topic name. No generic encouragement.
5. Learning plan items must map directly to weak topics identified above. If there were no weak topics, say so and suggest stretch goals instead.
6. Do NOT use phrases like "your journey", "keep it up", "great job", "moving forward", "in conclusion".
7. Communication section must reference actual patterns from this session — not generic interview advice.

Return ONLY valid JSON, no markdown:
{{
  "quick_snapshot": "2-3 sentences. Name the strongest specific signal and the clearest gap. Reference actual turn numbers. This must read like it was written only for this candidate.",
  "readiness_statement": "One sentence. Is candidate ready for their stated level? If not, what specifically is missing? Be direct.",
  "strengths": [
    {{
      "title": "short title of the strength",
      "turn": "T4",
      "quote": "short phrase quoted from their actual answer (under 20 words)",
      "explanation": "why this specific answer was strong for a {resume['level'].replace('_',' ')} in {resume['domain'].replace('_',' ')} (2 sentences max)"
    }}
  ],
  "growth_areas": [
    {{
      "topic": "topic name",
      "turn": "T8",
      "question": "the actual question text shortened to under 15 words",
      "gap": "what was missing or wrong in their answer (1-2 sentences, specific)",
      "fix": "one concrete action — specific resource name + what to do with it (1-2 sentences)"
    }}
  ],
  "communication": {{
    "structure": "one observation about how they structured answers in this session",
    "confidence": "one observation about confidence pattern — reference whether it dropped on harder questions",
    "numbers": "did they use quantitative values or stay qualitative — cite a specific example",
    "unknowns": "how they handled questions they could not answer — reference the actual turn if applicable"
  }},
  "learning_plan": [
    {{
      "action": "specific practice action tied to a weak topic above",
      "resource": "exact resource name — book title + chapter, or tool name",
      "timeline": "2 weeks"
    }}
  ],
  "reviewer_note": "3-4 sentences. Address by first name. Reference one specific strong moment by topic. Reference the main gap by topic. End with one concrete next step. Professional tone — like a senior engineer giving feedback after an interview panel, not a coach."
}}"""
        narrative=call_llm_json([{"role":"user","content":narrative_prompt}],
                                 temperature=0.4, max_tokens=2000, retries=2,
                                 _session_id=sid, _step="LLM_question")
        if not narrative:
            first_name=resume.get("candidate_name","Candidate").split()[0]
            narrative={
                "quick_snapshot":f"{resume.get('candidate_name','Candidate')} completed {len(scored)} technical questions in {resume['domain'].replace('_',' ')}. Report generation encountered an issue — key data is still available below.",
                "readiness_statement":"Unable to generate readiness statement. Please review the topic breakdown.",
                "strengths":[{"title":"Completed the session","turn":"—","quote":"—","explanation":"Participation data is recorded. Full narrative unavailable."}],
                "growth_areas":[{"topic":list(topic_performance.keys())[0] if topic_performance else "General","turn":"—","question":"—","gap":"Full analysis unavailable.","fix":resources[0] if resources else "Review core domain textbook."}],
                "communication":{"structure":"Data recorded","confidence":"Data recorded","numbers":"Data recorded","unknowns":"Data recorded"},
                "learning_plan":[{"action":f"Review weak topics: {', '.join([t for t,d in topic_performance.items() if d['rating'] in ('Weak','Needs Work')][:3]) or 'core fundamentals'}","resource":resources[0] if resources else "Domain textbook","timeline":"2 weeks"}],
                "reviewer_note":f"{first_name}, your session data has been recorded. The platform encountered an issue generating the full narrative. Contact support if this persists."
            }

        # ── Final return — candidate fields + admin fields ───────────────────────
    return {
        # Candidate-facing
        "candidate_name":   resume.get("candidate_name","Candidate"),
        "domain":           resume["domain"],
        "level":            resume["level"],
        "sufficient_data":  SUFFICIENT,
        "turns_completed":  len(scored),
        "scores": {
            "technical":     technical_score,
            "communication": communication_score,
            "confidence":    confidence_score,
            "overall":       overall,
            "grade":         grade,
        },
        **narrative,
        # Admin-only fields
        "_admin": {
            "trajectory":         trajectory,
            "max_difficulty":     max_difficulty,
            "honest_admissions":  honest_admissions,
            "topic_performance":  topic_performance,
            "integrity_level":    integrity_level,
            "integrity_flags":    integrity_flags,
            "suspicion_score":    suspicion_score,
            "signal_count":       suspicion_data.get("signal_count",0),
            "critical_verdict":   suspicion_data.get("critical_verdict",False),
            "recovery_events":    recovery_summary,
            "notable_moments":    session.get("notable_moments",[]),
            "genuine_signals":    session.get("genuine_signals",[]),
            "smooth_talker":      session.get("smooth_talker_detected",False),
        },
        "observability": _obs_session_summary(sid),
    }


# ════════════════════════════════════════════════════════════
# CORE INTERVIEW ROUTES
# ════════════════════════════════════════════════════════════
@app.get("/", response_class=HTMLResponse)
async def index():
    with open("templates/index.html","r",encoding="utf-8") as f: return f.read()

@app.get("/interview", response_class=HTMLResponse)
async def interview_ui():
    with open("templates/voice_agent_ui.html","r",encoding="utf-8") as f: return f.read()

@app.post("/api/parse-resume")
async def parse_resume_endpoint(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > 5_000_000: raise HTTPException(413, "File too large. Max 5MB.")
    ext = file.filename.rsplit(".",1)[-1].lower() if "." in file.filename else "txt"
    if ext=="pdf":
        if not content.startswith(b"%PDF-"): raise HTTPException(400,"Not a valid PDF.")
        try:
            import pdfplumber
            with tempfile.NamedTemporaryFile(suffix=".pdf",delete=False) as tmp: tmp.write(content); tmp_path=tmp.name
            text=""
            with pdfplumber.open(tmp_path) as pdf:
                for page in pdf.pages: text+=(page.extract_text() or "")+"\n"
            os.unlink(tmp_path)
        except Exception as e: raise HTTPException(400,f"PDF error: {e}")
    elif ext in ("docx","doc"):
        try:
            import docx2txt
            with tempfile.NamedTemporaryFile(suffix=".docx",delete=False) as tmp: tmp.write(content); tmp_path=tmp.name
            text=docx2txt.process(tmp_path); os.unlink(tmp_path)
        except Exception as e: raise HTTPException(400,f"DOCX error: {e}")
    else: text=content.decode("utf-8",errors="ignore")
    return JSONResponse(parse_resume(text))

@app.post("/api/create-session")
async def create_session(data: SessionCreate):
    sid=str(uuid.uuid4())
    # If frontend sends already-parsed JSON (voice_agent_ui.html does this),
    # use it directly instead of re-parsing — avoids name becoming "Candidate"
    resume = None
    try:
        candidate = json.loads(data.resume_text)
        if isinstance(candidate, dict) and candidate.get("candidate_name") and candidate.get("domain"):
            resume = candidate
    except Exception:
        pass
    if not resume:
        resume = parse_resume(data.resume_text, _session_id=sid)
    # Resume gaps — domain topics NOT in candidate's skills
    domain = resume.get("domain", "physical_design")
    domain_topics_list = DOMAIN_TOPICS.get(domain, [])
    candidate_skills_set = set(s.lower() for s in (resume.get("vlsi_skills",[]) + resume.get("tools",[]) + resume.get("skills",[])))
    candidate_projects_text = " ".join(resume.get("key_projects",[])).lower()
    resume_gaps = [t for t in domain_topics_list if t.lower() not in candidate_skills_set and t.lower() not in candidate_projects_text]
    # Returning candidate
    candidate_key = f"{resume.get('candidate_name','').lower().strip()}|{resume.get('email','').lower().strip()}"
    previous_sessions_list = candidate_history.get(candidate_key, [])
    is_returning = len(previous_sessions_list) > 0
    starting_difficulty = 1
    if is_returning and previous_sessions_list:
        last_s = previous_sessions_list[-1]
        starting_difficulty = min(4, max(0, last_s.get("difficulty_level", 1)))
    session={"id":sid,"mode":data.mode,"resume":resume,"phase":"greeting","turn":0,"warmup_turns":0,"warmup_performance":"pending","warmup_conversation":[],"difficulty_level":starting_difficulty,"consecutive_strong":0,"consecutive_weak":0,"history":[],"topics_covered":[],"anchor_count":0,"last_topic":None,"last_question_type":None,"last_eval_quality":"adequate","last_confidence":"medium","anticheat_events":[],"behavioral_baseline":None,"pause_history":[],"trajectory_type":"unknown","hint_events":[],"notable_moments":[],"suspicion_events":[],"smooth_talker_signals":[],"smooth_talker_detected":False,"smooth_talker_score":0,"genuine_signals":[],"contradiction_asked":{},"topic_suspicion":{},"started_at":time.time(),"cached_first_question":None,"cached_first_audio":None,"resume_gaps":resume_gaps,"topic_performance":{},"running_suspicion":0,"is_returning":is_returning,"previous_sessions":previous_sessions_list,"candidate_key":candidate_key,"tts_enabled":TTS_ENABLED,"no_answer_count":0,"off_topic_count":0,"candidate_profile":{}}
    sessions[sid]=session
    try:
        first_q=generate_greeting(session)
        first_audio=synthesize_speech(first_q["question"], session_id=sid)
        session["cached_first_question"]=first_q; session["cached_first_audio"]=first_audio
    except Exception as e: print(f"Pre-generation failed: {e}")
    return JSONResponse({"session_id":sid,"resume":resume})

@app.get("/api/get-session")
async def get_session(session_id: str):
    session=sessions.get(session_id)
    if not session: raise HTTPException(404,"Session not found")
    return JSONResponse({"session_id":session_id,"mode":session.get("mode","mock"),"resume":session.get("resume",{}),"turn":session.get("turn",0),"phase":session.get("phase","warmup")})

@app.post("/api/start-interview")
async def start_interview(data: dict):
    sid=data.get("session_id"); session=sessions.get(sid)
    if not session: raise HTTPException(404,"Session not found")
    if session["phase"]=="greeting" and session.get("cached_first_question"):
        result=session["cached_first_question"]; audio=session.get("cached_first_audio","")
        session["cached_first_question"]=None; session["cached_first_audio"]=None
    elif session["phase"]=="greeting":
        result=generate_greeting(session); audio=synthesize_speech(result["question"],session_id=sid)
    elif session["phase"]=="warmup":
        result=generate_warmup_question(session); audio=synthesize_speech(result["question"],session_id=sid)
    else:
        result=generate_question(session); audio=synthesize_speech(result["question"],session_id=sid)
    session["warmup_conversation"].append(f"Interviewer: {result['question']}")
    entry={"turn":session["turn"],"phase":session["phase"],"question":result["question"],"question_type":result.get("question_type","warmup"),"topic":result.get("topic","warmup"),"difficulty":result.get("difficulty","basic"),"answer":None,"evaluation":None,"behavioral_flags":[],"answer_duration_sec":0,"word_count":0,"filler_rate":0,"pronoun_rate":0,"thinking_pause_sec":0,"input_mode":"text","correction_rate":0,"above_level":False,"contradiction_inconsistency":False,"warmup_decision":result.get("warmup_decision")}
    session["history"].append(entry); session["turn"]+=1
    session["last_topic"]=result.get("topic"); session["last_question_type"]=result.get("question_type","warmup")
    should_end=result.get("warmup_decision")=="end_not_ready"
    if should_end: session["phase"]="ended"; session["warmup_performance"]="poor"
    return JSONResponse({"question":result["question"],"question_type":result.get("question_type","warmup"),"turn":session["turn"],"phase":session["phase"],"audio":audio,"difficulty":result.get("difficulty","basic"),"should_end":should_end,"warmup_decision":result.get("warmup_decision"),"resume":session.get("resume",{})})


@app.post("/api/submit-answer")
@limiter.limit("20/minute")
async def submit_answer(request: Request, data: AnswerSubmit):
    session=sessions.get(data.session_id)
    if not session: raise HTTPException(404,"Session not found")
    sid=data.session_id
    current_entry=session["history"][-1] if session["history"] else None
    if current_entry:
        current_entry["answer"]=data.answer; current_entry["answer_duration_sec"]=data.answer_duration_sec
        current_entry["word_count"]=data.word_count; current_entry["thinking_pause_sec"]=data.thinking_pause_sec
        current_entry["input_mode"]=data.input_mode; current_entry["filler_rate"]=count_fillers(data.answer)
        current_entry["pronoun_rate"]=count_personal_pronouns(data.answer); current_entry["correction_rate"]=count_self_corrections(data.answer)
        dev=analyze_behavioral_deviation(session,data.answer,data.answer_duration_sec,data.word_count,data.thinking_pause_sec,data.input_mode,current_entry.get("difficulty","basic"))
        current_entry["behavioral_flags"]=dev["flags"]; current_entry["behavioral_deviation"]=dev["deviation_score"]
    if session["phase"]=="greeting":
        session["phase"]="warmup"; result=generate_warmup_question(session); session["warmup_conversation"].append(f"Interviewer: {result['question']}")
    elif session["phase"]=="warmup":
        session["warmup_turns"]+=1; session["warmup_conversation"].append(f"Candidate: {data.answer}")
        if session["warmup_turns"]>=3:
            session["phase"]="interview"; compute_baseline(session); result=generate_question(session); result["warmup_feedback"]="Let's begin the technical interview!"
        else:
            result=generate_warmup_question(session,data.answer); session["warmup_conversation"].append(f"Interviewer: {result['question']}")
    elif session["phase"]=="ready_check":
        answer_lower=data.answer.lower()
        if any(word in answer_lower for word in ["yes","ready","proceed","sure","okay","ok"]):
            session["phase"]="interview"; compute_baseline(session); result=generate_question(session)
        else:
            session["phase"]="ended"; session["warmup_performance"]="declined"
            result={"question":"No problem. Please take your time to prepare and come back when you're ready. Good luck!","question_type":"farewell"}
    else:
        NOISE_PATTERNS = {"[background noise]","[silence]","[laughs]","[whistles]","[clicking]","[music]","[coughing]","[inaudible]","[noise]","[static]"}
        answer_stripped = data.answer.strip().lower()
        is_noise = answer_stripped in {p.lower() for p in NOISE_PATTERNS} or len(answer_stripped) <= 2 or data.word_count <= 1
        if is_noise and session["phase"] == "interview":
            session["no_answer_count"] = session.get("no_answer_count",0) + 1
            if current_entry:
                current_entry["evaluation"] = {"quality":"no_answer","accuracy":"not_applicable","confidence_level":"low","quadrant":"honest_confused","score":0,"score_reasoning":"No audible answer","notes":f"Noise: {data.answer[:50]}","level_gap":0}
            if session["no_answer_count"] >= 3:
                candidate_name_n = strip_initials(session["resume"].get("candidate_name","Candidate"))
                session["phase"] = "ended"
                result = {"question":f"{candidate_name_n}, we haven't been able to hear your responses. Check your microphone and come back anytime.","question_type":"farewell"}
            else:
                result = generate_question(session)
        else:
            if not is_noise: session["no_answer_count"] = 0
            result = generate_question(session, data.answer)

    if current_entry and result.get("evaluation"):
        eval_data=result["evaluation"]; current_entry["evaluation"]=eval_data
        quality=eval_data.get("quality","adequate"); confidence=eval_data.get("confidence_level","medium")
        score=5
        try: score=int(eval_data.get("score") or 5)
        except: pass
        level_gap=eval_data.get("level_gap",0)
        current_entry["level_gap"]=level_gap
        session["last_eval_quality"]=quality; session["last_confidence"]=confidence
        # Off-topic tracking
        if eval_data.get("accuracy") == "off_topic":
            session["off_topic_count"] = session.get("off_topic_count",0) + 1
            record_notable(session,session["turn"]-1,current_entry["question"],data.answer,"concern_flag",f"Off-topic answer #{session['off_topic_count']} at turn {session['turn']-1}")
        else:
            session["off_topic_count"] = 0
        complexity=assess_answer_complexity(session,data.answer,score,current_entry.get("difficulty","basic"),session["resume"]["level"])
        current_entry["above_level"]=complexity["above_level"]
        if complexity["above_level"] and not session.get("smooth_talker_detected"):
            record_notable(session,session["turn"]-1,current_entry["question"],data.answer,"positive_signal",f"Answer sophistication above calibrated level at turn {session['turn']-1}: {complexity['flag']}")
        extra=result.get("_extra")
        if extra and extra.get("angle") and extra.get("pair"):
            pair=extra["pair"]; angle=extra["angle"]
            inconsistent=record_contradiction_result(session,pair["topic"],angle,eval_data,session["turn"]-1)
            current_entry["contradiction_inconsistency"]=inconsistent
            if inconsistent: record_notable(session,session["turn"]-1,current_entry["question"],data.answer,"concern_flag",f"Contradiction detected on '{pair['topic']}' at turn {session['turn']-1}")
        elif current_entry.get("question_type")=="contradiction":
            topic=current_entry.get("topic","")
            if topic and session["contradiction_asked"].get(topic)!="angle_1_asked":
                session["contradiction_asked"][topic]="angle_1_asked"; session["contradiction_asked"][f"{topic}_turn"]=session["turn"]-1
                session["contradiction_asked"][f"{topic}_angle1_score"]=score; session["contradiction_asked"][f"{topic}_angle1_accuracy"]=eval_data.get("accuracy","partial")
        update_smooth_talker(session,eval_data,current_entry.get("question_type",""))
        if result.get("hint_given"): record_hint(session,session["turn"]-1,current_entry.get("topic",""),result.get("hint_text","Hint given"))
        evaluate_recovery(session,session["turn"]-1,data.answer,score)
        if quality=="honest_admission": record_notable(session,session["turn"]-1,current_entry["question"],data.answer,"positive_signal",f"Honest admission at turn {session['turn']-1} on {current_entry.get('topic','')}")
        elif eval_data.get("quadrant")=="dangerous_fake": record_notable(session,session["turn"]-1,current_entry["question"],data.answer,"concern_flag",f"Confident+wrong at turn {session['turn']-1} on {current_entry.get('topic','')}")
        elif quality=="strong" and current_entry.get("difficulty") in ("advanced","expert"): record_notable(session,session["turn"]-1,current_entry["question"],data.answer,"positive_signal",f"Strong answer on {current_entry.get('difficulty','')} {current_entry.get('topic','')} at turn {session['turn']-1}")
        # ── Delegate difficulty + trajectory + coverage map updates ─────────
        process_evaluation(session, eval_data,
                           current_entry.get("topic",""),
                           result.get("_concept_node_id",""))
        # Update candidate memory profile for realistic conversational feel
        from agent import update_candidate_profile
        update_candidate_profile(session, data.answer, eval_data,
                                  current_entry.get("topic",""))

    topic=result.get("topic","general")
    if topic and topic not in session["topics_covered"]: session["topics_covered"].append(topic)
    if result.get("question_type")=="personal_anchor": session["anchor_count"]=session.get("anchor_count",0)+1
    entry={"turn":session["turn"],"phase":session["phase"],"question":result["question"],"question_type":result["question_type"],"topic":topic,"difficulty":result.get("difficulty",DIFFICULTY_LABELS[session["difficulty_level"]]),"answer":None,"evaluation":None,"behavioral_flags":[],"answer_duration_sec":0,"word_count":0,"filler_rate":0,"pronoun_rate":0,"thinking_pause_sec":0,"input_mode":"text","correction_rate":0,"above_level":False,"contradiction_inconsistency":False}
    session["history"].append(entry); session["turn"]+=1
    session["last_topic"]=topic; session["last_question_type"]=result["question_type"]

    # Early stop check
    struggling_end=False
    if session["phase"]=="interview" and session["turn"]>=8:
        recent_interview=[h for h in session["history"] if h.get("evaluation") and h["phase"]=="interview" and (h.get("evaluation") or {}).get("quality") not in ("warmup",None)]
        is_real_mode=session.get("mode")=="real"
        if len(recent_interview)>=3:
            if is_real_mode:
                last_3=recent_interview[-3:]
                if all(h["evaluation"].get("quality") in ("weak","honest_admission") and (h["evaluation"].get("score") or 5)<=3 for h in last_3):
                    struggling_end=True; session["phase"]="ended"; session["early_end_reason"]="struggling_real"
                    candidate_name=strip_initials(session["resume"].get("candidate_name","Candidate"))
                    result["question"]=f"Thank you {candidate_name}, I appreciate your time today. We've covered several topics and I have a good understanding of where you stand. We'll wrap up here. You'll receive a detailed feedback report shortly."
                    result["question_type"]="farewell"
            elif len(recent_interview)>=4:
                last_4=recent_interview[-4:]
                if all(h["evaluation"].get("quality") in ("weak","honest_admission") and (h["evaluation"].get("score") or 5)<=3 for h in last_4):
                    struggling_end=True; session["phase"]="ended"; session["early_end_reason"]="struggling"
                    candidate_name=strip_initials(session["resume"].get("candidate_name","Candidate"))
                    result["question"]=f"Alright {candidate_name}, let's pause here. I can see some of these topics are challenging right now, and that's completely okay. I'm going to generate a detailed report with specific areas to focus on and resources that will help you prepare."
                    result["question_type"]="farewell"

    # Off-topic early stop
    off_topic_end = False
    if session.get("off_topic_count",0) >= 3 and session["phase"] == "interview":
        off_topic_end = True
        session["phase"] = "ended"
        candidate_name_ot = strip_initials(session["resume"].get("candidate_name","Candidate"))
        domain_name_ot = session["resume"].get("domain","VLSI").replace("_"," ")
        result["question"] = f"{candidate_name_ot}, several answers were unrelated to the questions. Let's stop here. Review core {domain_name_ot} topics and come back when ready."
        result["question_type"] = "farewell"
    technical_turns=session["turn"]-session.get("warmup_turns",0)-1
    should_end=(technical_turns>=20 or session["phase"]=="ended" or struggling_end or off_topic_end or result.get("warmup_decision")=="end_not_ready")
    audio=synthesize_speech(result["question"], session_id=sid)
    return JSONResponse({"question":result["question"],"question_type":result.get("question_type","interview"),"turn":session["turn"],"phase":session["phase"],"audio":audio,"difficulty":result.get("difficulty",DIFFICULTY_LABELS[session["difficulty_level"]]),"should_end":should_end,"hint_given":result.get("hint_given",False),"hint_text":result.get("hint_text"),"warmup_decision":result.get("warmup_decision"),"warmup_performance":session.get("warmup_performance","pending")})

@app.get("/api/stream-tts")
async def stream_tts_endpoint(text: str, session_id: str = ""):
    if not text: raise HTTPException(400,"No text provided")
    if pocket_tts_model and pocket_tts_voice_state:
        try:
            audio_b64=synthesize_speech_pocket(text); audio_bytes=base64.b64decode(audio_b64)
            return StreamingResponse(iter([audio_bytes]),media_type="audio/wav",headers={"Content-Length":str(len(audio_bytes))})
        except Exception as e: print(f"Pocket TTS failed in stream: {e}")
    return StreamingResponse(stream_tts(text),media_type="audio/mpeg",headers={"Transfer-Encoding":"chunked"})

@app.post("/api/transcribe")
@limiter.limit("30/minute")
async def transcribe_endpoint(request: Request, audio: UploadFile = File(...), session_id: str = Form(...)):
    import asyncio
    audio_bytes=await audio.read()
    ext=audio.filename.rsplit(".",1)[-1] if "." in audio.filename else "webm"
    if len(audio_bytes)<1000:
        return JSONResponse({"transcript":"","avg_confidence":0.0,"low_confidence":True,"corrupted_terms":[],"needs_repeat":False})
    loop=asyncio.get_event_loop()
    result=await loop.run_in_executor(None, transcribe_audio, audio_bytes, ext, session_id)
    return JSONResponse(result)

@app.post("/api/anticheat-event")
async def anticheat_event(data: AntiCheatEvent):
    session=sessions.get(data.session_id)
    if not session: return JSONResponse({"ok":False})
    session["anticheat_events"].append({"event_type":data.event_type,"turn":data.turn,"timestamp":data.timestamp,"metadata":data.metadata})
    # Update running suspicion — but do NOT increase difficulty (causes false early ends)
    # Difficulty is controlled only by answer quality, not anti-cheat signals
    suspicion_weights = {"tab_switch":5,"paste_event":10,"dom_overlay":15,"ai_answer_overlay":20,
                         "ai_extension_detected":15,"canary_triggered":15,"screen_share":8,
                         "head_turned":3,"eye_reading":5,"eye_scanning":8}
    session["running_suspicion"] = session.get("running_suspicion",0) + suspicion_weights.get(data.event_type, 2)
    return JSONResponse({"ok":True})

@app.post("/api/generate-report")
async def generate_report_endpoint(data: ReportRequest):
    session=sessions.get(data.session_id)
    if not session: raise HTTPException(404,"Session not found")
    # Check if deferred turns require expert review before report
    from evaluation_validator import should_defer_report, get_deferred_summary
    if should_defer_report(session):
        deferred = get_deferred_summary(session)
        return JSONResponse({
            "status": "pending_expert_review",
            "message": f"{deferred['count']} turns could not be auto-scored and require expert review before the report can be generated.",
            "deferred_turns": deferred["turns"],
        }, status_code=202)
    try: return JSONResponse(generate_report(session))
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500,f"Report generation failed: {str(e)}")


# ════════════════════════════════════════════════════════════
# AUTH ROUTES
# ════════════════════════════════════════════════════════════
@app.post("/api/auth/login")
async def api_login(data: LoginRequest):
    user=PLATFORM_USERS.get(data.username) or _approved_reviewers.get(data.username)
    if not user or not pwd_ctx.verify(data.password, user["hash"]):
        raise HTTPException(401,"Invalid credentials")
    token=_create_token({"sub":data.username,"role":user["role"]})
    resp = JSONResponse({"ok":True,"role":user["role"]})
    _set_auth_cookie(resp, token)
    return resp

@app.post("/api/auth/logout")
async def api_logout():
    resp = JSONResponse({"ok":True})
    resp.delete_cookie("_vlsi_tok", path="/")
    return resp

@app.get("/api/auth/me")
async def api_me(user: dict = Depends(get_current_user)):
    return JSONResponse({"username":user.get("sub"),"role":user.get("role")})

@app.post("/api/auth/reviewer/register")
async def reviewer_register(data: ReviewerRegister):
    if data.username in PLATFORM_USERS or data.username in _approved_reviewers: raise HTTPException(409,"Username already exists")
    if any(r["username"]==data.username for r in _pending_reviewers): raise HTTPException(409,"Registration already pending")
    _pending_reviewers.append({"username":data.username,"hash":pwd_ctx.hash(data.password),"name":data.name,"designation":data.designation,"organisation":data.organisation,"domain":data.domain,"requested_at":time.time()})
    return JSONResponse({"ok":True,"message":"Registration submitted. Admin will approve your access."})

@app.get("/api/admin/reviewers/pending")
async def get_pending_reviewers(_=Depends(require_admin)):
    return JSONResponse([{k:v for k,v in r.items() if k!="hash"} for r in _pending_reviewers])

@app.post("/api/admin/reviewers/approve/{username}")
async def approve_reviewer(username: str, _=Depends(require_admin)):
    reg=next((r for r in _pending_reviewers if r["username"]==username),None)
    if not reg: raise HTTPException(404,"Pending registration not found")
    _approved_reviewers[username]={"hash":reg["hash"],"role":"reviewer","meta":reg}
    _pending_reviewers.remove(reg)
    return JSONResponse({"ok":True,"approved":username})

@app.delete("/api/admin/reviewers/{username}")
async def revoke_reviewer(username: str, _=Depends(require_admin)):
    if username in _approved_reviewers: del _approved_reviewers[username]; return JSONResponse({"ok":True})
    raise HTTPException(404,"Reviewer not found")

# ════════════════════════════════════════════════════════════
# OBSERVABILITY ROUTES  (real data — no more fake logs)
# ════════════════════════════════════════════════════════════
@app.get("/api/observability/summary")
async def obs_summary(window: int = 86400, _=Depends(require_reviewer_or_admin)):
    return JSONResponse(_obs_platform_summary(window_seconds=window))

@app.get("/api/observability/logs")
async def obs_logs(session_id: Optional[str]=None, step: Optional[str]=None,
                   obs_status: Optional[str]=None, limit: int=200,
                   _=Depends(require_reviewer_or_admin)):
    return JSONResponse(_obs_get_logs(session_id=session_id, step=step, obs_status=obs_status, limit=limit))

@app.get("/api/observability/session/{session_id}")
async def obs_session(session_id: str, _=Depends(require_reviewer_or_admin)):
    return JSONResponse(_obs_session_summary(session_id))

# ════════════════════════════════════════════════════════════
# ADMIN ROUTES  (auth-gated)
# ════════════════════════════════════════════════════════════
@app.get("/admin", response_class=HTMLResponse)
async def admin_page():
    with open("templates/admin.html","r",encoding="utf-8") as f: return f.read()

@app.get("/api/admin/sessions")
async def admin_sessions(_=Depends(require_reviewer_or_admin)):
    result=[]
    for sid,session in sessions.items():
        scored=[h for h in session["history"] if h.get("evaluation") and h["phase"]!="warmup" and (h.get("evaluation") or {}).get("quality") not in ("warmup",None)]
        scores=[]
        for h in scored:
            try: scores.append(int(h["evaluation"].get("score") or 5))
            except: pass
        avg_score=round(sum(scores)/len(scores)*10,1) if scores else 0
        result.append({"session_id":sid,"domain":session["resume"].get("domain",""),"level":session["resume"].get("level",""),"phase":session["phase"],"turn":session["turn"],"avg_score":avg_score,"anticheat_count":len(session.get("anticheat_events",[])),"smooth_talker":session.get("smooth_talker_detected",False),"trajectory":session.get("trajectory_type","unknown"),"signal_count":count_active_signals(session,scored),"started_at":session.get("started_at",0),"candidate_name":session["resume"].get("candidate_name","")})
    return JSONResponse(sorted(result,key=lambda x:x["started_at"],reverse=True))

@app.get("/api/admin/session/{session_id}")
async def admin_session_detail(session_id: str, _=Depends(require_reviewer_or_admin)):
    session=sessions.get(session_id)
    if not session: raise HTTPException(404,"Session not found")
    history=session["history"]
    scored=[h for h in history if h.get("evaluation") and h["phase"]!="warmup" and (h.get("evaluation") or {}).get("quality") not in ("warmup",None)]
    turn_log=[]
    for h in history:
        eval_data=h.get("evaluation") or {}
        turn_log.append({"turn":h["turn"],"phase":h["phase"],"question_type":h.get("question_type",""),"topic":h.get("topic",""),"difficulty":h.get("difficulty",""),"question":h.get("question",""),"answer":h.get("answer","") or "","word_count":h.get("word_count",0),"answer_duration_sec":round(h.get("answer_duration_sec",0),1),"thinking_pause_sec":round(h.get("thinking_pause_sec",0),1),"input_mode":h.get("input_mode","text"),"filler_rate":round(h.get("filler_rate",0),3),"pronoun_rate":round(h.get("pronoun_rate",0),3),"correction_rate":round(h.get("correction_rate",0),3),"behavioral_flags":h.get("behavioral_flags",[]),"behavioral_deviation":round(h.get("behavioral_deviation",0),2),"above_level":h.get("above_level",False),"contradiction_inconsistency":h.get("contradiction_inconsistency",False),"quality":eval_data.get("quality",""),"accuracy":eval_data.get("accuracy",""),"confidence_level":eval_data.get("confidence_level",""),"quadrant":eval_data.get("quadrant",""),"score":eval_data.get("score",""),"score_reasoning":eval_data.get("score_reasoning",""),"notes":eval_data.get("notes","")})
    contradiction=session.get("contradiction_asked",{}); contradiction_log=[]
    for key,val in contradiction.items():
        if isinstance(val,str) and val in ("angle_1_asked","complete"):
            contradiction_log.append({"topic":key,"status":val,"angle1_score":contradiction.get(f"{key}_angle1_score"),"angle1_accuracy":contradiction.get(f"{key}_angle1_accuracy"),"inconsistent":contradiction.get(f"{key}_inconsistent",False)})
    raw_scores=[]
    for h in scored:
        try: raw_scores.append({"turn":h["turn"],"score":int(h["evaluation"].get("score") or 5),"topic":h.get("topic",""),"quadrant":(h.get("evaluation") or {}).get("quadrant","")})
        except: pass
    return JSONResponse({"session_id":session_id,"resume":session["resume"],"phase":session["phase"],"turn":session["turn"],"difficulty_level":session["difficulty_level"],"trajectory":session.get("trajectory_type","unknown"),"smooth_talker_detected":session.get("smooth_talker_detected",False),"smooth_talker_score":session.get("smooth_talker_score",0),"smooth_talker_signals":session.get("smooth_talker_signals",[]),"signal_count":count_active_signals(session,scored),"behavioral_baseline":session.get("behavioral_baseline") or {},"pause_history":session.get("pause_history",[]),"turn_log":turn_log,"anticheat_log":session.get("anticheat_events",[]),"contradiction_log":contradiction_log,"recovery_log":session.get("hint_events",[]),"notable_moments":session.get("notable_moments",[]),"genuine_signals":session.get("genuine_signals",[]),"suspicion_events":session.get("suspicion_events",[]),"raw_scores":raw_scores,"topics_covered":session.get("topics_covered",[]),"anchor_count":session.get("anchor_count",0),"expert_reviews":session.get("expert_reviews",[]),"observability":_obs_session_summary(session_id)})

# ════════════════════════════════════════════════════════════
# EXPERT REVIEW ROUTES
# ════════════════════════════════════════════════════════════
@app.post("/api/admin/review")
async def submit_review(data: ReviewSubmit, user: dict = Depends(require_reviewer_or_admin)):
    session=sessions.get(data.session_id)
    if not session: raise HTTPException(404,"Session not found")
    review_record={"review_id":f"R-{secrets.token_hex(4).upper()}","session_id":data.session_id,"question_turn":data.question_turn,"reviewer":user.get("sub","unknown"),"reviewed_at":time.time(),"reviewed_at_str":datetime.now().isoformat(),"ai_score":data.ai_score,"human_score":data.human_score,"score_delta":round(data.human_score-data.ai_score,1),"dimension_assessments":data.dimension_assessments,"error_flags":data.error_flags,"concept_corrections":data.concept_corrections,"behavior_ratings":data.behavior_ratings,"verdict":data.verdict,"overall_feedback":data.overall_feedback}
    _reviews_store.append(review_record)
    session.setdefault("expert_reviews",[]).append(review_record)
    return JSONResponse({"ok":True,"review_id":review_record["review_id"],"recorded_at":review_record["reviewed_at_str"]})

@app.get("/api/admin/review/{session_id}")
async def get_session_reviews(session_id: str, _=Depends(require_reviewer_or_admin)):
    return JSONResponse([r for r in _reviews_store if r["session_id"]==session_id])

@app.get("/api/admin/reviews/all")
async def get_all_reviews(limit: int=100, _=Depends(require_admin)):
    return JSONResponse(list(reversed(_reviews_store))[:limit])

# ════════════════════════════════════════════════════════════
# HEALTH
# ════════════════════════════════════════════════════════════
@app.post("/api/toggle-tts")
async def toggle_tts(data: dict):
    sid = data.get("session_id"); enabled = data.get("enabled", True)
    if sid:
        session = sessions.get(sid)
        if not session: raise HTTPException(404, "Session not found")
        session["tts_enabled"] = enabled
        return JSONResponse({"ok":True,"tts_enabled":enabled,"scope":"session"})
    global TTS_ENABLED; TTS_ENABLED = enabled
    return JSONResponse({"ok":True,"tts_enabled":enabled,"scope":"global"})

@app.get("/api/tts-status")
async def tts_status():
    return JSONResponse({"tts_enabled": TTS_ENABLED})

@app.post("/api/end-session")
async def end_session(data: dict):
    sid = data.get("session_id"); session = sessions.get(sid)
    if not session: raise HTTPException(404, "Session not found")
    session["phase"] = "ended"
    save_candidate_history(session)
    return JSONResponse({"ok":True})

@app.get("/health")
async def health():
    return JSONResponse({"status":"ok","service":"vlsi-interview-platform","version":"2.0.0","sessions":len(sessions),"reviews":len(_reviews_store),"logs_tracked":len(_call_logs)})

@app.get("/api/agent/stats/{session_id}")
async def agent_stats_endpoint(session_id: str, _=Depends(require_reviewer_or_admin)):
    session=sessions.get(session_id)
    if not session: raise HTTPException(404,"Session not found")
    return JSONResponse(get_agent_stats(session))

# ════════════════════════════════════════════════════════════
# LMS LAUNCH
# ════════════════════════════════════════════════════════════
@app.post("/lms/launch")
async def lms_launch(request: Request, response: Response):
    body=await request.json()
    token=body.get("token") or request.headers.get("Authorization","").replace("Bearer ","")
    if not token: raise HTTPException(400,"No token provided")
    try:
        payload=_decode_token(token)
    except Exception: raise HTTPException(401,"Invalid or expired LMS token")
    client_id=payload.get("client_id","")
    lms_secret=os.getenv(f"LMS_SECRET_{client_id.upper().replace('-','_').replace(' ','_')}")
    if not lms_secret: raise HTTPException(403,f"Unknown client: {client_id}")
    try:
        import jose.jwt as _jwt
        _jwt.decode(token, lms_secret, algorithms=["HS256"])
    except Exception: raise HTTPException(401,"LMS token signature invalid")
    user_id=payload.get("user_id","unknown")
    session_token=_create_token({"sub":user_id,"role":"student","client_id":client_id,"domain":payload.get("domain","physical_design"),"level":payload.get("level","trained_fresher"),"callback_url":payload.get("callback_url","")})
    _set_auth_cookie(response,session_token)
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/interview",status_code=303)

@app.get("/lms/report/{session_id}")
async def lms_report(session_id: str, client_id: str, _=Depends(get_current_user)):
    session=sessions.get(session_id)
    if not session: raise HTTPException(404,"Session not found")
    if session["phase"] not in ("ended","generating_report"):
        return JSONResponse({"status":"in_progress"},status_code=202)
    report=generate_report(session)
    return JSONResponse(report)

# ════════════════════════════════════════════════════════════
# STARTUP
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("VLSI Interview Platform starting...")
    print(f"  CORS origins: {_ALLOWED_ORIGINS}")
    print(f"  Admin user:   {ADMIN_USER}")
    print(f"  JWT secret:   {'from env' if os.getenv('JWT_SECRET') else 'RANDOM — set JWT_SECRET in .env'}")
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)