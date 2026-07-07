from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from states import CalorieTrackerState, UserProfileSchema


def calculate_local_tdee(profile: dict) -> tuple[int, int]:
    w, h, a = profile["weight_kg"], profile["height_cm"], profile["age"]
    if profile["gender"] == "male":
        bmr = (10 * w) + (6.25 * h) - (5 * a) + 5
    else:
        bmr = (10 * w) + (6.25 * h) - (5 * a) - 161

    activity_multipliers = {
        "sedentary": 1.2, "lightly_active": 1.375,
        "moderately_active": 1.55, "very_active": 1.725
    }
    multiplier = activity_multipliers.get(profile["activity_level"], 1.2)
    tdee = int(bmr * multiplier)
    return tdee, tdee - 500


async def profile_agent_node(state: CalorieTrackerState):
    print("\n👤 [Profile Agent]: מנתח או מעדכן את נתוני הפרופיל שלך...")

    # אתחול מקומי של המודל לטובת המשימה הספציפית
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)

    system_instruction = (
        "אתה סוכן פרופיל משתמש רפואי ותזונתי.\n"
        "תפקידך לחלץ מתוך השיחה את נתוני המשתמש: גיל, מגדר, גובה, משקל ורמת פעילות."
    )

    messages_with_context = [SystemMessage(content=system_instruction)] + state["messages"]
    structured_llm = llm.with_structured_output(UserProfileSchema)

    try:
        profile_data = await structured_llm.ainvoke(messages_with_context)
        profile_dict = profile_data.model_dump()

        tdee, target = calculate_local_tdee(profile_dict)

        success_msg = (
            f"הפרופיל שלך עודכן בהצלחה במערכת! 🎉\n"
            f"• קצב חילוף החומרים היומי שלך (TDEE): **{tdee}** קלוריות.\n"
            f"• יעד הגירעון הקלורי היומי שלך הוא: **{target}** קלוריות."
        )

        return {
            "messages": [AIMessage(content=success_msg)],
            "user_profile": profile_dict,
            "tdee": tdee,
            "target_calories": target,
            "next_agent": "FINISH"
        }
    except Exception:
        missing_prompt = "כדי לחשב את הגירעון הקלורי המדויק שלך, אנא ציין את הגיל, המשקל, הגובה, המגדר ורמת הפעילות שלך."
        return {
            "messages": [AIMessage(content=missing_prompt)],
            "next_agent": "FINISH"
        }