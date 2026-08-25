# main.py
import os
import asyncio
from datetime import date
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from dotenv import load_dotenv

load_dotenv()
GOOGLE_KEY = os.getenv("GEMINI_API_KEY")
if not GOOGLE_KEY:
    print("❌ שגיאה: מפתח GEMINI_API_KEY לא נמצא ב-.env")
    exit(1)

os.environ["GEMINI_API_KEY"] = GOOGLE_KEY
os.environ["GOOGLE_API_KEY"] = GOOGLE_KEY

from states import CalorieTrackerState
from agents.supervisor import supervisor_node
from agents.profile_agent import profile_agent_node
from agents.food_analyzer import food_analyzer_node

# בניית הגרף
workflow = StateGraph(CalorieTrackerState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Profile", profile_agent_node)
workflow.add_node("FoodAnalyzer", food_analyzer_node)

workflow.add_edge(START, "Supervisor")


def graph_router(state: CalorieTrackerState):
    return state.get("next_agent", "FINISH")


workflow.add_conditional_edges(
    "Supervisor",
    graph_router,
    {
        "Profile": "Profile",
        "FoodAnalyzer": "FoodAnalyzer",
        "FINISH": END
    }
)
workflow.add_edge("Profile", "Supervisor")
workflow.add_edge("FoodAnalyzer", "Supervisor")


async def main():
    print("\n====================================================")
    print("🍏 אפליקציית מעקב תזונה מבוססת סוכנים (Google Gemini)")
    print("====================================================\n")

    async with AsyncSqliteSaver.from_conn_string("checkpoints.sqlite") as memory:
        app = workflow.compile(checkpointer=memory)
        config = {"configurable": {"thread_id": "user_hanoch"}}

        while True:
            try:
                current_state = await app.aget_state(config)
                values = current_state.values if current_state else {}

                # איפוס יומי אוטומטי
                today_str = str(date.today())
                last_date = values.get("last_active_date")
                consumed = values.get("consumed_today", 0)

                if last_date != today_str:
                    consumed = 0

                target = values.get("target_calories", 0)
                if target > 0:
                    remaining = target - consumed
                    print(
                        f"\n📊 [סטטוס יומי - {today_str}] נצרך: {consumed}/{target} קלוריות | נותר: {remaining} קלוריות")
                else:
                    print(f"\n👤 [סטטוס - {today_str}] טרם הוגדר פרופיל מלא.")

                loop = asyncio.get_event_loop()
                user_input = await loop.run_in_executor(None, input, "\nאתם: ")

                if user_input.lower() == 'exit':
                    print("להתראות!")
                    break

                if not user_input.strip():
                    continue

                existing_msgs = values.get("messages", [])
                initial_msg_count = len(existing_msgs)

                input_payload = {
                    "messages": [HumanMessage(content=user_input.strip())],
                    "last_active_date": today_str,
                    "consumed_today": consumed
                }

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