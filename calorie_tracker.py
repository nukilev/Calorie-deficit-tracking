import os
import asyncio
from typing import Annotated, Literal, TypedDict, Optional
from pydantic import BaseModel, Field
from PIL import Image
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
#from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
#from dotenv import load_dotenv
from utils.llm import get_agent_llm
#load_dotenv()

GOOGLE_KEY = os.getenv("GOOGLE_KEY")
os.environ["GEMINI_API_KEY"] = GOOGLE_KEY
os.environ["GOOGLE_API_KEY"] = GOOGLE_KEY

class UserProfileSchema(BaseModel):
    """מבנה נתונים מובנה לחילוץ נתוני המשתמש על ידי הסוכן"""
    age: int = Field(description="גיל המשתמש בשנים")
    gender: Literal["male", "female"] = Field(description="מגדר המשתמש - male או female")
    height_cm: int = Field(description="גובה המשתמש בסנטימטרים")
    weight_kg: float = Field(description="משקל המשתמש הנוכחי בקילוגרמים")
    activity_level: Literal["sedentary", "lightly_active", "moderately_active", "very_active"] = Field(
        description="רמת פעילות: sedentary (יושבני), lightly_active (אימונים קלים), moderately_active (3-5 אימונים בשבוע), very_active (אימונים עצימים יום-יומיים)"
    )

class FoodItem(BaseModel):
    """מבנה נתונים עבור פריט מזון בודד שנמצא במנה"""
    name: str = Field(description="שם מאכל או רכיב (למשל: לאפה, חזה עוף, שמן זית)")
    estimated_weight_g: int = Field(description="המשקל המשוער בגרמים של הרכיב או המנה")
    calories: int = Field(description="כמות הקלוריות עבור פריט זה")
    protein_g: float = Field(description="כמות החלבון בגרמים")
    carbs_g: float = Field(description="כמות הפחמימות בגרמים")
    fat_g: float = Field(description="כמות השומן בגרמים")

class MealAnalysis(BaseModel):
    """סיכום תזונתי מלא של כל מה שהמשתמש אכל בארוחה הנוכחית"""
    items: list[FoodItem] = Field(description="רשימת כל פריטי המזון שזוהו בטקסט או בתמונה")
    total_calories: int = Field(description="סך כל הקלוריות של הארוחה (סיכום של כל הפריטים)")
    confidence_explanation: str = Field(description="הסבר קצר על בסיס מה הוערכו הכמויות והקלוריות")

class CalorieTrackerState(TypedDict):
    # ניהול ההודעות הרגיל
    messages: Annotated[list[BaseMessage], lambda x, y: x + y]
    # משתני בקרה מספריים למעקב גירעון
    user_profile: Optional[dict]
    tdee: int
    target_calories: int          # יעד קלורי יומי מותאם למשתמש
    consumed_today: int           # סך הקלוריות שנצרכו היום
    current_image_path: Optional[str]  # נתיב לקובץ תמונה (אם המשתמש העלה צילום של אוכל)
    next_agent: str

llm = get_agent_llm(model_name="claude-opus-4-8", temperature=0.1)


def calculate_local_tdee(profile: dict) -> tuple[int, int]:
    """מחשב באופן מקומי ומיידי את ה-BMR, TDEE ויעד הגירעון לפי נוסחת מילר/מיפלין"""
    w, h, a = profile["weight_kg"], profile["height_cm"], profile["age"]

    # חישוב BMR בסיסי לפי מגדר
    if profile["gender"] == "male":
        bmr = (10 * w) + (6.25 * h) - (5 * a) + 5
    else:
        bmr = (10 * w) + (6.25 * h) - (5 * a) - 161

    # מכפיל רמת פעילות
    activity_multipliers = {
        "sedentary": 1.2,
        "lightly_active": 1.375,
        "moderately_active": 1.55,
        "very_active": 1.725
    }

    multiplier = activity_multipliers.get(profile["activity_level"], 1.2)
    tdee = int(bmr * multiplier)

    # הגדרת גירעון קלורי בריא של 500 קלוריות פחות מההוצאה
    target = tdee - 500
    return tdee, target


async def food_analyzer_node(state: CalorieTrackerState):
    print("\n🍏 [Food Analyzer]: מנתח את הארוחה שלכם...")

    system_prompt = (
        "אתה תזונאי מומחה ומנהל יומן קלוריות חכם.\n"
        "תפקידך לנתח את קלט המשתמש (בין אם מדובר בתיאור טקסטואלי חופשי או בתמונה של אוכל/מוצר).\n"
        "עליך לפרק את המנה לרכיבים הבסיסיים שלה, להעריך משקלים בדיוק מירבי, ולחשב קלוריות, חלבונים, פחמימות ושומנים.\n"
        "היה ריאליסטי - קח בחשבון רכיבים 'שקופים' כמו שמן טיגון, רטבים, וחמאה אם המנה מרמזת עליהם."
    )

    # שליפת הודעת המשתמש האחרונה
    user_message = state["messages"][-1].content

    # הכנת תוכן ההודעה למודל (תומך במולטי-מודאליות)
    content_list = [{"type": "text", "text": f"{system_prompt}\n\nהודעת המשתמש או שאלתו: {user_message}"}]

    # בדיקה האם יש תמונה ב-State שצריך לנתח
    if state.get("current_image_path"):
        try:
            img_path = state["current_image_path"]
            if os.path.exists(img_path):
                print(f"📸 נמצאה תמונה בנתיב: {img_path}. מזרק אותה לתוך ה-LLM...")
                pil_img = Image.open(img_path)
                content_list.append({"type": "image_url", "image_url": pil_img})
        except Exception as img_err:
            print(f"❌ שגיאה בטעינת התמונה: {img_err}")

    # הגדרת פלט מובנה קשיח (Structured Output) לפי המחלקה ה-Pydantic שהגדרנו
    structured_llm = llm.with_structured_output(MealAnalysis)

    analysis_result: MealAnalysis = await structured_llm.ainvoke([HumanMessage(content=content_list)])

    summary_text = f"סיווגתי את הארוחה שלך והוספתי ליומן:\n"
    for item in analysis_result.items:
        summary_text += f"• {item.name} ({item.estimated_weight_g} גרם) -> {item.calories} קלוריות | חלבון: {item.protein_g}ג'\n"
    summary_text += f"\n🔥 **סך הכל קלוריות לארוחה זו:** {analysis_result.total_calories} קלוריות.\n"
    summary_text += f"💡 *הערת התזונאי:* {analysis_result.confidence_explanation}"

    # עדכון משתני ה-State: הוספת הקלוריות שחושבו לסך היומי
    new_consumed = state["consumed_today"] + analysis_result.total_calories

    return {
        "messages": [AIMessage(content=summary_text)],
        "consumed_today": new_consumed,
        "current_image_path": None,  # איפוס נתיב התמונה לאחר שהיא נותחה בהצלחה
        "next_agent": "FINISH"
    }

workflow = StateGraph(CalorieTrackerState)
workflow.add_node("FoodAnalyzer", food_analyzer_node)
workflow.add_edge(START, "FoodAnalyzer")
workflow.add_edge("FoodAnalyzer", END)

app = workflow.compile()


async def main():
    # אתחול ה-State עם ערכים התחלתיים
    initial_state: CalorieTrackerState = {
        "messages": [HumanMessage(content="אכלתי המבורגר בלחמנייה עם צ'יפס קטן וקטשופ")],
        "target_calories": 2000,
        "consumed_today": 0,
        "current_image_path": None,
        "next_agent": ""
    }

    print("🚀 מריץ בדיקה ראשונית על הסוכן עם קלט טקסט...")
    result = await app.ainvoke(initial_state)
    print("\n--- תשובת הגרף ---")
    print(result["messages"][-1].content)
    print(f"\nקלוריות שנצברו ב-State המרכזי: {result['consumed_today']} קלוריות.")


if __name__ == "__main__":
    asyncio.run(main())