
# api_gptoss.py
import os
import logging
import time
from collections import defaultdict
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="GPT-OSS Predictive Maintenance API")

BASE_MODEL = os.environ.get("BASE_MODEL", "openai/gpt-oss-20b")
LORA_PATH = os.environ.get("LORA_PATH", "./lora_gptoss_maintenance")
API_AUTH_TOKEN = os.environ.get("API_AUTH_TOKEN", "")
MAX_PROMPT_LENGTH = 2000
RATE_LIMIT_REQUESTS = 30
RATE_LIMIT_WINDOW = 60  # seconds

# Rate limiting state
request_counts = defaultdict(list)
security = HTTPBearer(auto_error=False)

pipe = None


def get_pipeline():
    global pipe
    if pipe is None:
        logger.info("Loading model: %s with LoRA: %s", BASE_MODEL, LORA_PATH)
        try:
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
            model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                load_in_4bit=True,
                device_map="auto",
                torch_dtype=torch.float16,
            )
            model = PeftModel.from_pretrained(model, LORA_PATH)
            pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error("Failed to load model: %s", e)
            raise
    return pipe


def check_rate_limit(client_ip: str):
    now = time.time()
    # Clean old entries
    request_counts[client_ip] = [
        t for t in request_counts[client_ip] if now - t < RATE_LIMIT_WINDOW
    ]
    if len(request_counts[client_ip]) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
    request_counts[client_ip].append(now)


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if not API_AUTH_TOKEN:
        # No token configured - allow access (dev mode)
        return
    if credentials is None or credentials.credentials != API_AUTH_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing API token")


class PromptInput(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_LENGTH)
    max_tokens: int = Field(default=150, ge=1, le=500)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": pipe is not None,
        "base_model": BASE_MODEL,
    }


@app.post("/infer")
def infer(input: PromptInput, request: Request, _=Depends(verify_token)):
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(client_ip)

    logger.info("Inference request from %s (prompt length: %d)", client_ip, len(input.prompt))

    try:
        model_pipe = get_pipeline()
        output = model_pipe(input.prompt, max_new_tokens=input.max_tokens)[0]["generated_text"]
        return {"response": output}
    except Exception as e:
        logger.error("Inference failed: %s", e)
        raise HTTPException(status_code=500, detail="Model inference failed. Please try again.")
