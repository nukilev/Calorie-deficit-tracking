# agents/supervisor.py
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, trim_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from states import CalorieTrackerState

class RoutingDecision(BaseModel):
    reasoning: str = Field(
        description="ניתוח מצב: מה המשתמש ביקש בהודעתו האחרונה, אילו סוכנים כבר ענו, ומה נשאר לבצע."
    )
    next: Literal["Profile", "FoodAnalyzer", "FINISH"] = Field(
        description="הסוכן הבא בתור לביצוע, או FINISH אם הכל טופל."
    )

async def supervisor_node(state: CalorieTrackerState):
    print("\n🧠 [Supervisor]: בוחן את תמונת המצב ומכריע...")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
    structured_llm = llm.with_structured_output(RoutingDecision)

    system_prompt = (
        "אתה מנהל עבודה במערכת מעקב תזונה מבוססת סוכנים.\n"
        "תפקידך לבחון את הודעת המשתמש האחרונה ואת התגובות שבאו אחריה:\n\n"
        "כללי הכרעה:\n"
        "1. אם המשתמש מסר פרטי פרופיל/משקל/גיל/גובה, וכבר קיימת תגובה של סוכן 'Profile' אחריה -> אין לנתב שוב ל-Profile!\n"
        "2. אם המשתמש דיווח על אוכל/ארוחה/תמונה, וכבר קיימת תגובה של סוכן 'FoodAnalyzer' אחריה -> אין לנתב שוב ל-FoodAnalyzer!\n"
        "3. נתב לסוכן (Profile או FoodAnalyzer) אך ורק אם המשתמש ביקש משהו שטרם טופל על ידי אותו סוכן בסבב הנוכחי.\n"
        "4. אם כל חלקי הבקשה של המשתמש טופלו כבר -> החזר FINISH מיד."
    )

    recent_messages = trim_messages(
        state.get("messages", []),
        max_tokens=4,
        token_counter=len,
        strategy="last",
        start_on="human"
    )

    decision = await structured_llm.ainvoke([SystemMessage(content=system_prompt)] + recent_messages)

    print(f"💭 [Supervisor נימוק]: {decision.reasoning}")
    print(f"👉 [Supervisor החלטה]: {decision.next}")

    return {"next_agent": decision.next}