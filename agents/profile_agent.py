# agents/profile_agent.py
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from states import CalorieTrackerState, UserProfileSchema


def calculate_local_tdee(profile: dict) -> tuple[int, int]:
    w = float(profile["weight_kg"])
    h = float(profile["height_cm"])
    a = int(profile["age"])

    if profile["gender"] == "male":
        bmr = (10 * w) + (6.25 * h) - (5 * a) + 5
    else:
        bmr = (10 * w) + (6.25 * h) - (5 * a) - 161

    multipliers = {
        "sedentary": 1.2, "lightly_active": 1.375,
        "moderately_active": 1.55, "very_active": 1.725
    }
    tdee = int(bmr * multipliers.get(profile.get("activity_level", "sedentary"), 1.2))
    return tdee, tdee - 500


async def profile_agent_node(state: CalorieTrackerState):
    print("\n👤 [Profile Agent]: מנתח או מעדכן את נתוני הפרופיל שלך...")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)

    current_profile = state.get("user_profile") or {}

    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    last_user_msg = user_messages[-1] if user_messages else state["messages"][-1]

    system_msg = SystemMessage(content=(
        "אתה סוכן חילוץ נתונים פיזיולוגיים. חלץ מתוך הודעת המשתמש: "
        "גיל (age), מגדר (gender - male/female), גובה בס\"מ (height_cm), משקל בק\"ג (weight_kg), "
        "ורמת פעילות (activity_level: sedentary/lightly_active/moderately_active/very_active)."
    ))

    structured_llm = llm.with_structured_output(UserProfileSchema)
    extracted = await structured_llm.ainvoke([system_msg, last_user_msg])

    new_data = {k: v for k, v in extracted.model_dump().items() if v is not None}
    updated_profile = {**current_profile, **new_data}

    required_fields = ["age", "gender", "height_cm", "weight_kg", "activity_level"]
    missing = [f for f in required_fields if f not in updated_profile]

    if missing:
        missing_names = {
            "age": "גיל", "gender": "מגדר", "height_cm": "גובה",
            "weight_kg": "משקל", "activity_level": "רמת פעילות"
        }
        heb_missing = ", ".join([missing_names[m] for m in missing])
        response_text = f"קיבלתי חלק מהפרטים! כדי לחשב את היעד המדויק, חסרים לי עדיין: {heb_missing}."

        return {
            "messages": [AIMessage(content=response_text, name="Profile")],
            "user_profile": updated_profile
        }

    tdee, target = calculate_local_tdee(updated_profile)
    response_text = (
        f"הפרופיל עודכן בהצלחה! 🎯\n"
        f"• משקל נוכחי: {updated_profile['weight_kg']} ק\"ג\n"
        f"• גובה: {updated_profile['height_cm']} ס\"מ\n"
        f"• הוצאה אנרגטית יומית (TDEE): **{tdee}** קלוריות\n"
        f"• יעד קלורי יומי לגירעון: **{target}** קלוריות"
    )

    return {
        "messages": [AIMessage(content=response_text, name="Profile")],
        "user_profile": updated_profile,
        "tdee": tdee,
        "target_calories": target
    }