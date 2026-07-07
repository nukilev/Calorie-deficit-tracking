# agents/supervisor.py
from typing import Literal, TypedDict
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from states import CalorieTrackerState


async def supervisor_node(state: CalorieTrackerState):
    print("\n🧠 [Supervisor]: מנתח לאן לנתב את הבקשה...")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
    prompt = (
        "אתה מנהל העבודה של אפליקציית הגירעון הקלורי.\n"
        "נתח את הודעת המשתמש האחרונה:\n"
        "- הודעה על המשתמש עצמו, גיל, משקל, גובה או הגדרת פרופיל -> נתב ל-Profile\n"
        "- דיווח על אוכל, ארוחה או מוצר שחוסל -> נתב ל-FoodAnalyzer\n"
        "- אם המשימה בוצעה והסוכנים ענו בהצלחה -> FINISH"
    )

    class RouteResponse(TypedDict):
        next: Literal["Profile", "FoodAnalyzer", "FINISH"]

    structured_llm = llm.with_structured_output(RouteResponse)
    response = await structured_llm.ainvoke([AIMessage(content=prompt)] + state["messages"])
    return {"next_agent": response["next"]}