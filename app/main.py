
import base64
import binascii
import secrets
from pathlib import Path
from uuid import uuid4

from fastapi import (
    FastAPI,
    File,
    Header,
    HTTPException,
    UploadFile,
)
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from fastapi.concurrency import run_in_threadpool

from pydantic import BaseModel, Field

from groq import Groq

from app.config import settings
from app.agent import graph


# --------------------------------------------------
# INITIALIZATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Medical Agent Educational API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins.split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Conversation-ID"
    ],
)

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "static"),
    name="static"
)


# Groq client
groq_client = Groq(
    api_key=settings.groq_api_key,
    timeout=45,
    max_retries=1
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=4000
    )

    history: list[dict[str, str]] = Field(
        default_factory=list,
        max_length=10
    )

    image_data: str | None = None


class SpeakRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=200
    )


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

def auth(authorization: str | None):

    if settings.api_token and not secrets.compare_digest(
        authorization or "",
        f"Bearer {settings.api_token}"
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid API token"
        )


# --------------------------------------------------
# IMAGE ANALYSIS USING GROQ VISION
# --------------------------------------------------

def inspect_image(data: str | None):

    if not data:
        return ""

    try:

        header, payload = data.split(",", 1)

        mime = header.split(";")[0].split(":")[1]

        if mime not in (
            "image/jpeg",
            "image/png",
            "image/webp"
        ):
            raise ValueError(
                "Only JPEG, PNG and WebP images are supported"
            )

        raw = base64.b64decode(
            payload,
            validate=True
        )

        if len(raw) > 5_000_000:
            raise ValueError(
                "Image must be under 5 MB"
            )

    except (ValueError, IndexError, binascii.Error) as exc:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid image: {exc}"
        )

    try:

        response = groq_client.chat.completions.create(

            model=settings.GROQ_VISION_MODEL,

            messages=[
                {
                    "role": "user",

                    "content": [

                        {
                            "type": "text",

                            "text": (
                                "Describe only objectively visible "
                                "medical-relevant features. "
                                "Do not diagnose diseases, estimate "
                                "severity, or claim that a condition "
                                "is absent. Mention image limitations "
                                "and uncertainty. This description "
                                "is not a medical diagnosis."
                            )
                        },

                        {
                            "type": "image_url",

                            "image_url": {
                                "url": data
                            }
                        }
                    ]
                }
            ],

            temperature=0.1,
            max_completion_tokens=500
        )

        return (
            response.choices[0].message.content or ""
        )

    except Exception as exc:

        print(
            "Vision error:",
            repr(exc),
            flush=True
        )

        raise HTTPException(
            status_code=502,
            detail="Groq image analysis failed"
        )


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def home():

    return (
        ROOT / "templates" / "index.html"
    ).read_text(encoding="utf-8")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health():

    return {

        "status": "ok",

        "configured": bool(
            settings.groq_api_key
            and settings.pinecone_api_key
        ),

        "groq": bool(settings.groq_api_key),

        "pinecone": bool(settings.pinecone_api_key),

        "tavily": bool(settings.tavily_api_key),

        "vision_model": settings.GROQ_VISION_MODEL,

        "chat_model": settings.groq_chat_model,

        "stt_model": settings.groq_stt_model,

        "tts_model": settings.groq_tts_model
    }


# --------------------------------------------------
# CHAT ENDPOINT
# --------------------------------------------------

@app.post("/api/chat")
def chat(

    payload: ChatRequest,

    authorization: str | None = Header(
        default=None
    ),

    conversation_id: str | None = Header(
        default=None,
        alias="X-Conversation-ID"
    )

):

    auth(authorization)

    if not settings.groq_api_key or not settings.pinecone_api_key:

        raise HTTPException(
            status_code=503,
            detail=(
                "Set GROQ_API_KEY and "
                "PINECONE_API_KEY in .env"
            )
        )

    history = [

        x for x in payload.history

        if x.get("role") in (
            "user",
            "assistant"
        )

        and isinstance(
            x.get("content"),
            str
        )

    ][:10]

    # Conversation thread
    thread_id = conversation_id or str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        # Analyze uploaded image
        observation = inspect_image(
            payload.image_data
        )

        # Execute LangGraph
        state = graph.invoke(

            {

                "question": payload.message,

                "history": history,

                "image_description": observation,

                "kb": [],

                "web": [],

                "answer": "",

                "route": ""

            },

            config=config
        )

        kb_sources = state.get("kb", [])

        web_sources = state.get("web", [])

        route = state.get("route", "")

        sources = [

            {
                "type": "pdf",
                "page": x.get("page"),
                "score": x.get("score")
            }

            for x in kb_sources

        ] + [

            {
                "type": "web",
                "url": x.get("url"),
                "title": x.get("title")
            }

            for x in web_sources

        ]

        tools = ["pinecone"]

        if route == "web" and settings.tavily_api_key:
            tools.append("tavily")

        if observation:
            tools.append("vision")

        return {

            "answer": state.get("answer", ""),

            "sources": sources,

            "tools": tools,

            "conversation_id": thread_id

        }

    except HTTPException:
        raise

    except Exception as exc:

        print(
            "Chat error:",
            repr(exc),
            flush=True
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "AI service failed. Check server logs, "
                "credentials, Pinecone index and connectivity."
            )
        )


# --------------------------------------------------
# SPEECH TO TEXT USING GROQ WHISPER
# --------------------------------------------------

@app.post("/api/transcribe")
async def transcribe(

    file: UploadFile = File(...),

    authorization: str | None = Header(
        default=None
    )

):

    auth(authorization)

    allowed_types = {

        "audio/webm",
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp3",
        "audio/mp4",
        "audio/m4a",
        "audio/ogg",
        "audio/flac",
        "audio/x-flac"

    }

    # Browsers send e.g. "audio/webm;codecs=opus" - drop the parameters
    content_type = (
        (file.content_type or "").split(";")[0].strip().lower()
    )

    if content_type == "video/webm":
        content_type = "audio/webm"

    if content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format"
        )

    data = await file.read(25_000_001)

    if not data:

        raise HTTPException(
            status_code=400,
            detail="Empty audio file"
        )

    if len(data) > 25_000_000:

        raise HTTPException(
            status_code=413,
            detail="Audio exceeds 25 MB"
        )

    try:

        # Run blocking SDK call outside the event loop
        result = await run_in_threadpool(

            lambda: groq_client.audio.transcriptions.create(

                file=(
                    file.filename or "voice.webm",
                    data
                ),

                model=settings.groq_stt_model,

                response_format="json",

                temperature=0.0

            )

        )

        return {
            "text": result.text
        }

    except Exception as exc:

        print(
            "Transcription error:",
            repr(exc),
            flush=True
        )

        raise HTTPException(
            status_code=502,
            detail="Groq speech transcription failed"
        )

    finally:

        await file.close()


# --------------------------------------------------
# TEXT TO SPEECH USING GROQ ORPHEUS
# --------------------------------------------------

@app.post("/api/speak")
def speak(

    payload: SpeakRequest,

    authorization: str | None = Header(
        default=None
    )

):

    auth(authorization)

    try:

        speech = groq_client.audio.speech.create(

            model=settings.groq_tts_model,

            voice=settings.groq_tts_voice,

            input=payload.text,

            response_format="wav"

        )

        return Response(

            content=speech.content,

            media_type="audio/wav",

            headers={
                "Content-Disposition": (
                    'inline; filename="medical_response.wav"'
                )
            }

        )

    except Exception as exc:

        print(
            "TTS error:",
            repr(exc),
            flush=True
        )

        detail = "Groq text-to-speech failed"

        if "model_terms_required" in str(exc):
            detail = (
                "Groq TTS terms not accepted. Accept them at "
                "https://console.groq.com/playground?"
                "model=canopylabs%2Forpheus-v1-english"
            )

        raise HTTPException(
            status_code=502,
            detail=detail
        )
