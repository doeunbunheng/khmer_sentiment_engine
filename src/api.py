"""FastAPI server — serves the production prediction pipeline, hardened.

Endpoints:
  GET  /health             -> model + DB status (no auth)
  POST /auth/login         -> {username, password} -> signed token (rate-limited + lockout)
  POST /predict            -> Bearer token required; {text, user_id?, consent?, names?}
  GET  /feedback           -> Bearer token + Admin role required; latest feedback rows

Security layers:
  1. HMAC-signed bearer tokens (src/common/security.py), 24h expiry, secret in .env
  2. Rate limits: /auth/login 5/min/IP, /predict 120/min/IP (env-tunable)
  3. Login lockout: 5 failed logins -> 15-min block
  4. Input caps: text <= 2000 chars (reject 422), username/password caps
  5. Admin-only /feedback (403 for non-admins)
  6. CORS locked to ALLOWED_ORIGINS env (never *)
  7. No PII logged: nothing here logs request bodies or tokens
  8. HTTPS: for non-localhost, run behind a TLS proxy or use
     `uvicorn src.api:app --ssl-keyfile key.pem --ssl-certfile cert.pem`

Run locally:
  .venv\\Scripts\\uvicorn src.api:app --host 127.0.0.1 --port 8000
"""

import os
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.requests import Request
from starlette.responses import JSONResponse

from src.common import db as common_db
from src.common.config import MODEL_DIR
from src.common.security import (
    create_token,
    login_blocked,
    register_login_attempt,
    verify_token,
)
from src.predict import ModelUnavailable, predict_and_save

LOGIN_LIMIT = os.getenv("API_LOGIN_LIMIT", "5/minute")
PREDICT_LIMIT = os.getenv("API_PREDICT_LIMIT", "120/minute")
FEEDBACK_LIMIT = os.getenv("API_FEEDBACK_LIMIT", "30/minute")

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(
    title="Khmer Sentiment Engine",
    description="3-class sentiment + business aspects + emotions for Khmer/English/mixed text.",
    version="1.1.0",
)
app.state.limiter = limiter


@app.on_event("startup")
def _warm_up_model():
    """Pre-load the model on startup so the first prediction is fast."""
    if os.getenv("MODEL_URL"):
        return
    try:
        from src.models.local_model import _load_production
        _load_production()
    except Exception:
        pass


@app.exception_handler(ModelUnavailable)
def _model_unavailable(request: Request, exc: ModelUnavailable):
    return JSONResponse(status_code=503, content={"detail": "Model service unavailable"})


@app.exception_handler(RateLimitExceeded)
def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"detail": "rate limit exceeded"})


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- auth -------------------------------------------------------------------

class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class LoginResponse(BaseModel):
    token: str
    user_id: int
    role: str
    expires_in_seconds: int


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: Optional[str] = Field(default=None, max_length=128)
    email: Optional[str] = Field(default=None, max_length=128)
    phone: Optional[str] = Field(default=None, max_length=32)


class RegisterResponse(BaseModel):
    user_id: int
    role: str
    message: str


@app.post("/auth/register", response_model=RegisterResponse, status_code=201)
@limiter.limit(LOGIN_LIMIT)
def register(request: Request, body: RegisterRequest):
    try:
        user_id = common_db.register_user(
            username=body.username,
            password=body.password,
            role="User",  # self-registration can never mint an Admin
            full_name=body.full_name,
            email=body.email,
            phone=body.phone,
        )
    except Exception:
        raise HTTPException(
            status_code=409,
            detail="username, email, or phone already registered",
        )
    if user_id is None:
        raise HTTPException(status_code=409, detail="registration failed")
    return RegisterResponse(user_id=user_id, role="User", message="registered")


@app.post("/auth/login", response_model=LoginResponse)
@limiter.limit(LOGIN_LIMIT)
def login(request: Request, body: LoginRequest):
    if login_blocked(body.username):
        raise HTTPException(
            status_code=429,
            detail="too many failed logins — account temporarily locked",
        )
    res = common_db.login_user(body.username, body.password)
    ok = bool(res.get("ok"))
    blocked, _ = register_login_attempt(body.username, ok)
    if blocked:
        raise HTTPException(
            status_code=429,
            detail="too many failed logins — account temporarily locked",
        )
    if not ok:
        raise HTTPException(status_code=401, detail="invalid credentials")
    from src.common.security import TOKEN_TTL_SECONDS

    return LoginResponse(
        token=create_token(res["user_id"], res["role"]),
        user_id=res["user_id"],
        role=res["role"],
        expires_in_seconds=TOKEN_TTL_SECONDS,
    )


_bearer = HTTPBearer(auto_error=False)


def _bearer_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
):
    if credentials is None:
        raise HTTPException(status_code=401, detail="missing bearer token")
    user = verify_token(credentials.credentials)
    if user is None:
        raise HTTPException(status_code=401, detail="invalid or expired token")
    return user


def _require_admin(user: dict = Depends(_bearer_token)):
    if user["role"] != "Admin":
        raise HTTPException(status_code=403, detail="admin role required")
    return user


# ---- predict ----------------------------------------------------------------

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=0, max_length=2000)
    user_id: Optional[int] = None
    consent: bool = False
    names: Optional[List[str]] = Field(default=None, max_length=50)


class PredictResponse(BaseModel):
    text: str
    language: str
    sentiment: str
    confidence: float
    uncertain: bool = Field(
        default=False,
        description="True when confidence is below model.uncertainty_threshold "
        "(default 0.90) — treat as 'ask the user' instead of a guess",
    )
    translated_text: Optional[str] = None
    aspects: dict
    analysis_id: Optional[int] = None
    saved_id: Optional[int] = None
    saved_error: Optional[bool] = None


@app.post("/predict", response_model=PredictResponse)
@limiter.limit(PREDICT_LIMIT)
def predict(request: Request, req: PredictRequest, user: dict = Depends(_bearer_token)):
    return predict_and_save(
        text=req.text,
        user_id=user["user_id"],
        consent=req.consent,
        names=req.names,
    )


# ---- correction (any logged-in user) -----------------------------------------

class CorrectionRequest(BaseModel):
    analysis_id: int
    original_label: str = Field(..., pattern=r"^(positive|negative|neutral)$")
    corrected_label: str = Field(..., pattern=r"^(positive|negative|neutral)$")
    text_preview: Optional[str] = Field(default=None, max_length=200)


class CorrectionResponse(BaseModel):
    success: bool
    correction_id: int


@app.post("/predict/correct", response_model=CorrectionResponse, status_code=201)
@limiter.limit(PREDICT_LIMIT)
def correct_prediction(request: Request, req: CorrectionRequest, user: dict = Depends(_bearer_token)):
    correction_id = common_db.save_correction(
        analysis_id=req.analysis_id,
        original_label=req.original_label,
        corrected_label=req.corrected_label,
        text_preview=req.text_preview,
        corrected_by=user["user_id"],
    )
    return CorrectionResponse(success=True, correction_id=correction_id)


# ---- corrections list (admin only) ------------------------------------------

class CorrectionRow(BaseModel):
    id: int
    analysis_id: int
    original_label: str
    corrected_label: str
    text_preview: Optional[str]
    corrected_by: Optional[str]
    created_at: str


@app.get("/corrections", response_model=List[CorrectionRow])
@limiter.limit(FEEDBACK_LIMIT)
def list_corrections(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    admin: dict = Depends(_require_admin),
):
    rows = common_db.fetch_corrections(limit=limit)
    return [
        CorrectionRow(
            id=r[0],
            analysis_id=r[1],
            original_label=r[2],
            corrected_label=r[3],
            text_preview=r[4],
            corrected_by=r[5],
            created_at=str(r[6]),
        )
        for r in rows
    ]


@app.get("/corrections/stats")
def correction_stats(request: Request, admin: dict = Depends(_require_admin)):
    return common_db.get_correction_stats()


# ---- feedback (admin only) --------------------------------------------------

class FeedbackRow(BaseModel):
    id: int
    user_id: int
    consent_granted: bool
    lang_detect: str
    sentiment: str
    confidence: float
    aspects: dict


@app.get("/feedback", response_model=List[FeedbackRow])
@limiter.limit(FEEDBACK_LIMIT)
def feedback(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    admin: dict = Depends(_require_admin),
):
    rows = common_db.fetch_feedback(limit=limit)
    return [
        FeedbackRow(
            id=r[0],
            user_id=r[1],
            consent_granted=r[2],
            lang_detect=r[5],
            sentiment=r[7],
            confidence=r[8],
            aspects=r[9],
        )
        for r in rows
    ]


# ---- health (open) ----------------------------------------------------------

@app.get("/health")
def health():
    db_ok = True
    try:
        common_db.connect().close()
    except Exception:
        db_ok = False
    return {"status": "ok", "model": MODEL_DIR.name, "db": db_ok}
