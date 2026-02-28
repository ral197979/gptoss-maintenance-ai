
# inference_gptoss_lora.py
# Run your fine-tuned GPT-OSS LoRA model in a CLI script

import os
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from peft import PeftModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_MODEL = os.environ.get("BASE_MODEL", "openai/gpt-oss-20b")
LORA_PATH = os.environ.get("LORA_PATH", "./lora_gptoss_maintenance")


def load_pipeline():
    logger.info("Loading model: %s with LoRA: %s", BASE_MODEL, LORA_PATH)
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


def main():
    pipe = load_pipeline()
    print("Model ready. Type 'exit' to quit.\n")
    while True:
        prompt = input("Enter sensor data (or 'exit'): ")
        if prompt.lower() == "exit":
            break
        if not prompt.strip():
            print("Empty input. Please enter sensor data.\n")
            continue
        if len(prompt) > 2000:
            print("Input too long (max 2000 chars). Please shorten it.\n")
            continue
        try:
            result = pipe(prompt, max_new_tokens=150)[0]["generated_text"]
            print("AI Maintenance Insight:\n", result, "\n")
        except Exception as e:
            logger.error("Inference failed: %s", e)
            print(f"Error during inference: {e}\n")


if __name__ == "__main__":
    main()
