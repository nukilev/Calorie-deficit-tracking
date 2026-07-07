# main.py
import os
import asyncio
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

# טעינת משתני סביבה מה-.env המקומי
load_dotenv()
GOOGLE_KEY = os.getenv("GOOGLE_KEY")
if not GOOGLE_KEY:
    print("❌ שגיאה: מפתח GEMINI_API_KEY לא נמצא בקובץ .env")
    exit(1)

os.environ["GEMINI_API_KEY"] = GOOGLE_KEY
os.environ["GOOGLE_API_KEY"] = GOOGLE_KEY

# ייבוא הרכיבים מהקבצים שפצלנו
from states import CalorieTrackerState
from agents.supervisor import supervisor_node
from agents.profile_agent import profile_agent_node
from agents.food_analyzer import food_analyzer_node

# בניית הגרף
workflow = StateGraph(CalorieTrackerState)

# רישום הצמתים
workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Profile", profile_agent_node)
workflow.add_node("FoodAnalyzer", food_analyzer_node)

workflow.add_edge(START, "Supervisor")


def graph_router(state: CalorieTrackerState):
    return state["next_agent"]


workflow.add_conditional_edges("Supervisor", graph_router,
                               {"Profile": "Profile", "FoodAnalyzer": "FoodAnalyzer", "FINISH": END})
workflow.add_edge("Profile", "Supervisor")
workflow.add_edge("FoodAnalyzer", "Supervisor")

app = workflow.compile()


async def main():
    print("\n====================================================")
    print("🍏 ברוכים הבאים לאפליקציית מעקב הגירעון הקלורי המודולרית!")
    print("• פקודות מיוחדות: 'exit' ליציאה.")
    print("• כדי לנתח תמונה: הקלידו את נתיב הקובץ המלא (למשל: C:\\temp\\meal.jpg)")
    print("====================================================\n")

    # אתחול ה-State הראשוני עם ערכים ריקים
    state: CalorieTrackerState = {
        "messages": [],
        "user_profile": None,
        "tdee": 0,
        "target_calories": 0,
        "consumed_today": 0,
        "current_image_path": None,
        "next_agent": ""
    }

    while True:
        try:
            # הדפסת שורת סטטוס קלורי מהירה בראש כל סבב
            if state["target_calories"] > 0:
                remaining = state["target_calories"] - state["consumed_today"]
                print(
                    f"📊 [סטטוס יומי] נצרך: {state['consumed_today']}/{state['target_calories']} קלוריות | נותר לגירעון: {remaining} קלוריות")
            else:
                print("👤 [סטטוס] פרופיל: טרם הוגדר (הזינו נתונים פיזיים כדי לחשב יעד)")

            # קבלת קלט מהמשתמש בצורה אסינכרונית שלא חוסמת את ה-Event Loop
            loop = asyncio.get_event_loop()
            user_input = await loop.run_in_executor(None, input, "אתם: ")

            if user_input.lower() == 'exit':
                print("להתראות ובהצלחה בגירעון!")
                break

            if not user_input.strip():
                continue

            # בדיקה חכמה: האם קלט המשתמש הוא נתיב לתמונה קיימת בדיסק?
            # אנחנו מורידים גרשיים אם המשתמש גרר את הקובץ לטרמינל
            clean_input = user_input.strip().strip('"').strip("'")

            if os.path.exists(clean_input) and clean_input.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                print(f"📸 המערכת זיהתה שהעלתם תמונה! נתיב: {clean_input}")
                state["current_image_path"] = clean_input
                # נבקש מהמשתמש להוסיף תיאור קצר או פשוט להגיד למודל לנתח
                text_description = await loop.run_in_executor(None, input,
                                                              "הוסיפו תיאור (או לחצו Enter לניתוח ויזואלי בלבד): ")
                user_message_content = text_description.strip() if text_description.strip() else "נתח את המזון שבתמונה המצורפת."
            else:
                user_message_content = user_input

            # הזרקת ההודעה החדשה לתוך מערך ההודעות של ה-State
            state["messages"].append(HumanMessage(content=user_message_content))

            # הרצת הגרף המודולרי שלנו
            state = await app.ainvoke(state)

            # הדפסת התשובה האחרונה של הסוכן שנבחר על ידי ה-Supervisor
            print(f"\n🤖 עוזר תזונה: {state['messages'][-1].content}\n")
            print("-" * 60)

        except Exception as e:
            print(f"❌ [שגיאה במערכת]: {e}")


if __name__ == "__main__":
    asyncio.run(main())