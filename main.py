# main.py
import os
import asyncio
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # Checkpointer אסינכרוני
from dotenv import load_dotenv

# טעינת משתני סביבה
load_dotenv()
GOOGLE_KEY = os.getenv("GOOGLE_KEY")
if not GOOGLE_KEY:
    print("❌ שגיאה: מפתח GEMINI_API_KEY לא נמצא בקובץ .env")
    exit(1)

os.environ["GEMINI_API_KEY"] = GOOGLE_KEY
os.environ["GOOGLE_API_KEY"] = GOOGLE_KEY

# ייבוא הרכיבים המודולריים
from states import CalorieTrackerState
from agents.supervisor import supervisor_node
from agents.profile_agent import profile_agent_node
from agents.food_analyzer import food_analyzer_node

# 1. בניית ה-Graph
workflow = StateGraph(CalorieTrackerState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Profile", profile_agent_node)
workflow.add_node("FoodAnalyzer", food_analyzer_node)

workflow.add_edge(START, "Supervisor")


def graph_router(state: CalorieTrackerState):
    return state["next_agent"]


workflow.add_conditional_edges(
    "Supervisor",
    graph_router,
    {"Profile": "Profile", "FoodAnalyzer": "FoodAnalyzer", "FINISH": END}
)
workflow.add_edge("Profile", "Supervisor")
workflow.add_edge("FoodAnalyzer", "Supervisor")


# 2. לולאת השיחה עם זיכרון שמור בדיסק
async def main():
    print("\n====================================================")
    print("🍏 אפליקציית מעקב קלורי עם זיכרון שמור (SQLite Persistent)")
    print("• הנתונים והשיחה יישמרו אוטומטית גם שתסגור ותפתח מחדש!")
    print("====================================================\n")

    # חיבור למסד הנתונים המקומי SQLite
    async with AsyncSqliteSaver.from_conn_string("checkpoints.sqlite") as memory:

        # קימפול הגרף יחד עם מנגנון הזיכרון
        app = workflow.compile(checkpointer=memory)

        # הגדרת מזהה שיחה/משתמש קבוע
        config = {"configurable": {"thread_id": "user_hanoch"}}

        while True:
            try:
                current_state = await app.aget_state(config)
                values = current_state.values if current_state else {}

                target = values.get("target_calories", 0)
                consumed = values.get("consumed_today", 0)

                if target > 0:
                    remaining = target - consumed
                    print(f"\n📊 [סטטוס יומי] נצרך: {consumed}/{target} קלוריות | נותר: {remaining} קלוריות")
                else:
                    print("\n👤 [סטטוס] טרם הוגדר פרופיל.")

                loop = asyncio.get_event_loop()
                user_input = await loop.run_in_executor(None, input, "\nאתם: ")

                if user_input.lower() == 'exit':
                    print("נתונים נשמרו בהצלחה ב-DB. להתראות!")
                    break

                if not user_input.strip():
                    continue

                # בדיקת תמונה
                clean_input = user_input.strip().strip('"').strip("'")
                image_path = None
                if os.path.exists(clean_input) and clean_input.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    print(f"📸 זיהוי תמונה: {clean_input}")
                    image_path = clean_input
                    text_desc = await loop.run_in_executor(None, input, "הוסף תיאור (או Enter): ")
                    user_msg = text_desc.strip() if text_desc.strip() else "נתח את המזון בתמונה."
                else:
                    user_msg = user_input

                existing_msgs = values.get("messages", [])
                initial_msg_count = len(existing_msgs)

                input_payload = {
                    "messages": [HumanMessage(content=user_msg)],
                    "current_image_path": image_path
                }

                # הרצת הגרף – LangGraph שומר אוטומטית ל-SQLite בעזרת ה-config
                final_state = await app.ainvoke(input_payload, config=config)

                all_msgs = final_state.get("messages", [])
                new_agent_replies = all_msgs[initial_msg_count + 1:]

                for msg in new_agent_replies:
                    sender = getattr(msg, "name", None) or "עוזר תזונה"
                    print(f"\n🤖 [{sender}]: {msg.content}")
                print("-" * 60)

            except Exception as e:
                print(f"❌ [שגיאה במערכת]: {e}")


if __name__ == "__main__":
    asyncio.run(main())