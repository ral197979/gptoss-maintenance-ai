
# streamlit_gptoss.py
import os
import logging
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

st.title("Predictive Maintenance AI")
st.markdown("Enter sensor readings and get AI maintenance suggestions.")

BASE_MODEL = os.environ.get("BASE_MODEL", "openai/gpt-oss-20b")
LORA_PATH = os.environ.get("LORA_PATH", "./lora_gptoss_maintenance")
MAX_PROMPT_LENGTH = 2000


@st.cache_resource
def load_pipeline():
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
        logger.info("Model loaded successfully")
        return pipeline("text-generation", model=model, tokenizer=tokenizer)
    except Exception as e:
        logger.error("Failed to load model: %s", e)
        st.error(f"Failed to load model: {e}")
        return None


pipe = load_pipeline()
user_input = st.text_area("Sensor Data Prompt:", height=150, max_chars=MAX_PROMPT_LENGTH)

if st.button("Get Maintenance Insight"):
    if not pipe:
        st.error("Model is not loaded. Check logs for details.")
    elif user_input.strip():
        try:
            with st.spinner("Analyzing sensor data..."):
                result = pipe(user_input, max_new_tokens=150)[0]["generated_text"]
            st.success("AI Suggestion:\n\n" + result)
            logger.info("Inference completed (prompt length: %d)", len(user_input))
        except Exception as e:
            logger.error("Inference failed: %s", e)
            st.error("Inference failed. Please try again.")
    else:
        st.warning("Please enter sensor input.")
