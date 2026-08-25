import os
import asyncio
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


async def test_call():
    print("בודק חיבור עוקף חסימת לקוח ל-AgentRouter...")

    # הוספת Headers שעוקפים את ה-Client Check
    custom_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json",
    }

    llm = ChatOpenAI(
        model="claude-opus-4-8",
        api_key=os.getenv("AGENTROUTER_API_KEY"),
        base_url=os.getenv("AGENTROUTER_BASE_URL", "https://agentrouter.org/v1"),
        default_headers=custom_headers,
        temperature=0.0
    )

    try:
        print("שולח פרומפט באנגלית...")
        res_en = await llm.ainvoke("Say hello in one word.")
        print(f"✅ הצלחה באנגלית: {res_en.content}")
    except Exception as e:
        print(f"❌ נכשל באנגלית: {e}")


if __name__ == "__main__":
    asyncio.run(test_call())