# utils/llm.py
import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


def get_agent_llm(model_name: str = "claude-opus-4-8", temperature: float = 0.0):
    api_key = os.getenv("AGENTROUTER_API_KEY")
    base_url = os.getenv("AGENTROUTER_BASE_URL", "https://agentrouter.org/v1")

    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )