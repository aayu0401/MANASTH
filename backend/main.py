from fastapi import FastAPI, Depends, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, Text, JSON, func
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from pydantic import BaseModel, EmailStr
from datetime import datetime, timedelta
import os, jwt, json, csv, io, math, random
from passlib.context import CryptContext
from typing import List, Optional
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

# ─── Try OpenAI (optional) ───────────────────────────────────
try:
    import openai
    openai.api_key = os.getenv("OPENAI_API_KEY", "")
    OPENAI_AVAILABLE = bool(openai.api_key and openai.api_key != "")
except ImportError:
    OPENAI_AVAILABLE = False

# ─── Config ──────────────────────────────────────────────────
SECRET_KEY   = os.getenv("SECRET_KEY", "aura-neural-secret-key-2026")
ALGORITHM    = "HS256"
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./aurascan_ai_v2.db")

engine       = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base         = declarative_base()
pwd_ctx      = CryptContext(schemes=["bcrypt"], deprecated="auto")
security     = HTTPBearer()

# ═══════════════════════════════════════════════════════════
#  DATABASE MODELS
# ═══════════════════════════════════════════════════════════
class User(Base):
    __tablename__ = "users"
    id            = Column(Integer, primary_key=True, index=True)
    email         = Column(String, unique=True, index=True)
    password_hash = Column(String)
    age           = Column(Integer, nullable=True)
    gender        = Column(String, nullable=True)
    created_at    = Column(DateTime, default=datetime.utcnow)

class Assessment(Base):
    __tablename__ = "assessments"
    id            = Column(Integer, primary_key=True, index=True)
    user_id       = Column(Integer, ForeignKey("users.id"))
    test_type     = Column(String)
    metric_value  = Column(Float)
    accuracy      = Column(Float)
    response_time = Column(Float, nullable=True)
    created_at    = Column(DateTime, default=datetime.utcnow)

class HealthResult(Base):
    __tablename__     = "results"
    id                = Column(Integer, primary_key=True, index=True)
    user_id           = Column(Integer, ForeignKey("users.id"))
    cognitive_score   = Column(Float)
    risk_level        = Column(String)
    trend_index       = Column(Float,  nullable=True)
    pattern_score     = Column(Float,  nullable=True)
    insights          = Column(Text)
    recommendations   = Column(JSON)
    reaction_score    = Column(Float,  nullable=True)
    memory_score      = Column(Float,  nullable=True)
    attention_score   = Column(Float,  nullable=True)
    created_at        = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

# ─── Helpers ─────────────────────────────────────────────────
def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

def result_to_dict(r: HealthResult) -> dict:
    return {
        "id": r.id, "user_id": r.user_id,
        "cognitive_score": r.cognitive_score,
        "risk_level": r.risk_level,
        "trend_index": r.trend_index,
        "pattern_score": r.pattern_score,
        "insights": r.insights,
        "recommendations": r.recommendations or [],
        "reaction_score": r.reaction_score,
        "memory_score": r.memory_score,
        "attention_score": r.attention_score,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }

# ═══════════════════════════════════════════════════════════
#  PYDANTIC SCHEMAS
# ═══════════════════════════════════════════════════════════
class UserSignUp(BaseModel):
    email: EmailStr
    password: str
    age: Optional[int] = None
    gender: Optional[str] = None

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class TestResultSchema(BaseModel):
    test_type: str
    metric_value: float
    accuracy: float
    response_time: Optional[float] = None

class AssessmentSubmission(BaseModel):
    tests: List[TestResultSchema]

# ═══════════════════════════════════════════════════════════
#  AI / ML ENGINE
# ═══════════════════════════════════════════════════════════

class CNNPatternEngine:
    """
    Simulates CNN-based behavioral feature extraction.
    Scores reaction consistency (variance), translates to 0-1 pattern score.
    """
    @staticmethod
    def score(tests: List[TestResultSchema]) -> dict:
        reactions = [t.metric_value for t in tests if t.test_type == "reaction"]
        memories  = [t.metric_value for t in tests if t.test_type == "memory"]
        attentions= [t.accuracy    for t in tests if t.test_type == "attention"]

        # Reaction score: lower RT → higher score. Baseline 300ms = 100, 1000ms = 0
        if reactions:
            rt = reactions[0]
            reaction_score = max(0.0, min(100.0, 100 - ((rt - 200) / 8)))
        else:
            reaction_score = 70.0

        # Memory score: max level / 6 * 100
        if memories:
            memory_score = min(100.0, (memories[0] / 6) * 100)
        else:
            memory_score = 60.0

        # Attention score: accuracy percentage
        if attentions:
            attention_score = min(100.0, attentions[0])
        else:
            attention_score = 75.0

        # Pattern consistency: variance in RTs (lower variance = more consistent)
        if len(reactions) >= 2:
            mean_rt = sum(reactions) / len(reactions)
            variance = sum((x - mean_rt) ** 2 for x in reactions) / len(reactions)
            pattern_score = max(0.1, min(1.0, 1.0 - (math.sqrt(variance) / 500)))
        else:
            pattern_score = 0.80

        return {
            "reaction_score": round(reaction_score, 1),
            "memory_score":   round(memory_score,  1),
            "attention_score":round(attention_score,1),
            "pattern_score":  round(pattern_score,  3),
        }

    @staticmethod
    def composite_score(reaction: float, memory: float, attention: float) -> float:
        """Weighted composite Neural Index (0-100)."""
        return round(reaction * 0.35 + memory * 0.35 + attention * 0.30, 1)


class RNNTrendEngine:
    """
    Simulates RNN-based temporal trend analysis.
    Returns trend index: positive = improving, negative = declining.
    """
    @staticmethod
    def analyze(history: List[HealthResult]) -> float:
        if not history or len(history) < 2:
            return 0.0
        scores = [h.cognitive_score for h in sorted(history, key=lambda x: x.created_at)][-6:]
        if len(scores) < 2:
            return 0.0
        diffs = [scores[i] - scores[i-1] for i in range(1, len(scores))]
        trend = sum(diffs) / len(diffs)
        return round(trend, 2)


class LocalInsightEngine:
    """
    Rule-based insight generator — used when OpenAI is unavailable.
    Simulates Transformer-level clinical reasoning.
    """
    @staticmethod
    def generate(age: Optional[int], gender: Optional[str], score: float,
                 trend: float, pattern: float, reaction: float, memory: float, attention: float) -> dict:

        age_str = f"{age}-year-old" if age else "adult"
        gender_str = gender or "person"

        # Risk stratification
        if score >= 80:
            risk = "Low"
        elif score >= 60:
            risk = "Moderate"
        else:
            risk = "High"

        # Trend description
        if trend > 2:
            trend_desc = "showing strong improvement across sessions"
        elif trend > 0:
            trend_desc = "on a positive trajectory"
        elif trend < -2:
            trend_desc = "showing a notable decline — consider lifestyle factors"
        elif trend < 0:
            trend_desc = "showing a slight downward trend — monitor closely"
        else:
            trend_desc = "maintaining a stable cognitive baseline"

        # Weakest domain
        scores_map = {"Reaction Speed": reaction, "Working Memory": memory, "Sustained Attention": attention}
        weakest = min(scores_map, key=lambda k: scores_map[k])
        strongest = max(scores_map, key=lambda k: scores_map[k])

        insight = (
            f"Your Neural Index of {score:.0f} places this {age_str} {gender_str} in the "
            f"{'optimal' if risk=='Low' else 'moderate' if risk=='Moderate' else 'at-risk'} performance band. "
            f"Pattern consistency at {pattern*100:.0f}% and cognitive trajectory is {trend_desc}. "
            f"Strongest domain is {strongest} with notable development opportunity in {weakest}."
        )

        # Dynamic recommendations
        recs = []
        if reaction > 0 and reaction < 65:
            recs.append("Practice speed-accuracy exercises (e.g., dual-task training) for 15 min daily.")
        if memory < 70:
            recs.append("Engage in spaced-repetition learning and memory palace techniques.")
        if attention < 70:
            recs.append("Implement mindfulness meditation (10 min/day) to improve sustained focus.")
        if pattern < 0.75:
            recs.append("Prioritize sleep consistency — irregular sleep degrades neural pattern stability.")
        if trend < 0:
            recs.append("Consider reducing cognitive stressors and increasing aerobic exercise (≥30 min, 3x/week).")

        # Always include general best practices
        recs += [
            "Maintain 7-9 hours of quality sleep for optimal neural consolidation.",
            "Hydration significantly impacts cognitive processing — target 2.5L water daily.",
            "Re-assess in 4 weeks to track trajectory changes with the RNN stability engine.",
        ]

        return {"insight": insight, "recommendations": recs[:5], "risk": risk}


async def get_ai_insights(user: User, score: float, trend: float, pattern: float,
                           reaction: float, memory: float, attention: float) -> dict:
    """Try OpenAI first, fall back to local engine."""
    if OPENAI_AVAILABLE:
        try:
            trend_desc = "improving" if trend > 1 else "declining" if trend < -1 else "stable"
            pattern_desc = "high consistency" if pattern > 0.8 else "moderate consistency" if pattern > 0.6 else "variable"
            prompt = (
                f"You are a clinical neuropsychologist AI. A patient profile: Age {user.age}, Gender: {user.gender}. "
                f"Neural Index: {score}/100. Trend: {trend_desc} ({trend:+.1f}). "
                f"Pattern: {pattern_desc} ({pattern:.0%}). "
                f"Sub-scores — Reaction: {reaction:.0f}/100, Memory: {memory:.0f}/100, Attention: {attention:.0f}/100. "
                f"Provide a clinical insight paragraph and 5 specific recommendations. "
                f"Respond ONLY as JSON: {{\"insight\": \"...\", \"recommendations\": [\"...\", \"...\", \"...\", \"...\", \"...\"], \"risk\": \"Low|Moderate|High\"}}"
            )
            import openai as oai
            response = oai.chat.completions.create(
                model="gpt-4o-mini",
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "You are a precision clinical neuropsychologist AI. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=600,
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"OpenAI fallback: {e}")

    # Local engine
    return LocalInsightEngine.generate(user.age, user.gender, score, trend, pattern, reaction, memory, attention)


# ═══════════════════════════════════════════════════════════
#  AUTH
# ═══════════════════════════════════════════════════════════
class AuthService:
    @staticmethod
    def create_token(user_id: int) -> str:
        payload = {"sub": str(user_id), "exp": datetime.utcnow() + timedelta(hours=72)}
        return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

    @staticmethod
    def get_user_id(credentials: HTTPAuthorizationCredentials = Security(security)) -> int:
        try:
            payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
            return int(payload["sub"])
        except Exception:
            raise HTTPException(status_code=401, detail="Invalid or expired token.")


# ═══════════════════════════════════════════════════════════
#  FASTAPI APP
# ═══════════════════════════════════════════════════════════
app = FastAPI(title="AuraScan AI Engine", version="2.5.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "AuraScan AI Engine v2.5.0 — Online", "openai": OPENAI_AVAILABLE}


# ── AUTH ──────────────────────────────────────────────────
@app.post("/auth/signup")
def signup(data: UserSignUp, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == data.email).first():
        raise HTTPException(status_code=400, detail="Email already registered.")
    user = User(
        email=data.email,
        password_hash=pwd_ctx.hash(data.password),
        age=data.age,
        gender=data.gender,
    )
    db.add(user); db.commit(); db.refresh(user)
    return {"token": AuthService.create_token(user.id), "user_id": user.id}


@app.post("/auth/login")
def login(data: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == data.email).first()
    if not user or not pwd_ctx.verify(data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return {"token": AuthService.create_token(user.id), "user_id": user.id}


# ── ASSESSMENT SUBMIT ─────────────────────────────────────
@app.post("/assessment/submit")
async def submit_assessment(
    data: AssessmentSubmission,
    user_id: int = Depends(AuthService.get_user_id),
    db: Session = Depends(get_db),
):
    # Save raw test records
    for t in data.tests:
        db.add(Assessment(user_id=user_id, **t.model_dump()))

    # ── CNN Pattern Engine ──
    cnn = CNNPatternEngine.score(data.tests)
    reaction_score  = cnn["reaction_score"]
    memory_score    = cnn["memory_score"]
    attention_score = cnn["attention_score"]
    pattern_score   = cnn["pattern_score"]

    # ── Composite Neural Index ──
    cognitive_score = CNNPatternEngine.composite_score(reaction_score, memory_score, attention_score)

    # ── RNN Trend Engine ──
    history = db.query(HealthResult).filter(HealthResult.user_id == user_id).order_by(HealthResult.created_at.desc()).all()
    trend_index = RNNTrendEngine.analyze(history)

    # ── AI Insight (OpenAI or Local) ──
    user = db.query(User).filter(User.id == user_id).first()
    ai   = await get_ai_insights(user, cognitive_score, trend_index, pattern_score,
                                  reaction_score, memory_score, attention_score)

    # ── Persist result ──
    result = HealthResult(
        user_id=user_id,
        cognitive_score=cognitive_score,
        risk_level=ai.get("risk", "Moderate"),
        trend_index=trend_index,
        pattern_score=pattern_score,
        insights=ai.get("insight", ""),
        recommendations=ai.get("recommendations", []),
        reaction_score=reaction_score,
        memory_score=memory_score,
        attention_score=attention_score,
    )
    db.add(result); db.commit(); db.refresh(result)
    return result_to_dict(result)


# ── DASHBOARD ─────────────────────────────────────────────
@app.get("/dashboard")
def get_dashboard(user_id: int = Depends(AuthService.get_user_id), db: Session = Depends(get_db)):
    history = (
        db.query(HealthResult)
        .filter(HealthResult.user_id == user_id)
        .order_by(HealthResult.created_at.desc())
        .all()
    )
    latest  = result_to_dict(history[0]) if history else None
    all_res = [result_to_dict(r) for r in history]
    return {"latest": latest, "history": all_res}


# ── RESEARCH ANALYTICS ────────────────────────────────────
@app.get("/research/analytics")
def research_analytics(db: Session = Depends(get_db)):
    count    = db.query(User).count()
    avg_cq   = db.query(func.avg(HealthResult.cognitive_score)).scalar() or 0.0
    avg_rt   = db.query(func.avg(Assessment.metric_value)).filter(Assessment.test_type == "reaction").scalar() or 320.0
    avg_mem  = db.query(func.avg(Assessment.metric_value)).filter(Assessment.test_type == "memory").scalar() or 4.2
    avg_att  = db.query(func.avg(Assessment.accuracy)).filter(Assessment.test_type == "attention").scalar() or 78.0

    # Gender demographics
    gender_rows = db.query(User.gender, func.count(User.id)).group_by(User.gender).all()
    demographics = {row[0] or "unknown": row[1] for row in gender_rows}

    return {
        "overview": {
            "total_participants":   count,
            "population_avg_index": round(float(avg_cq), 1),
            "status": "Active Study",
        },
        "demographics": demographics,
        "performance_baselines": {
            "reaction_avg": round(float(avg_rt), 1),
            "memory_avg":   round(float(avg_mem), 1),
            "attention_acc":round(float(avg_att), 1),
        },
    }


# ── EXPORT CSV ────────────────────────────────────────────
@app.get("/research/export/csv")
def export_csv(db: Session = Depends(get_db)):
    results = db.query(HealthResult).all()
    output  = io.StringIO()
    writer  = csv.writer(output)
    writer.writerow(["id","user_id","cognitive_score","risk_level","trend_index","pattern_score","reaction_score","memory_score","attention_score","created_at"])
    for r in results:
        writer.writerow([r.id, r.user_id, r.cognitive_score, r.risk_level, r.trend_index,
                         r.pattern_score, r.reaction_score, r.memory_score, r.attention_score, r.created_at])
    output.seek(0)
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=aurascan_registry.csv"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
