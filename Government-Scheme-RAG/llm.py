# from urllib import response

# from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os
# from groq import Groq
load_dotenv()

from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

MODEL = "openai/gpt-oss-120b"


def llm_call(messages,
             temperature=0,
             max_tokens=256,
             reasoning_effort="low"):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort
        )



        return response.choices[0].message.content
    except Exception as e:
        if "429" in str(e):
            return "⚠️ Rate limit reached. Please try again later."
        else:
            raise e
