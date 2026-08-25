# agents/food_analyzer.py
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from states import CalorieTrackerState, MealAnalysis
from tools.vision_tool import analyze_food_image
from tools.food_api import search_food_product


async def food_analyzer_node(state: CalorieTrackerState):
    print("\n🍏 [Food Analyzer]: מנתח את הארוחה שלכם...")

    image_path = state.get("current_image_path")
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    last_user_msg = user_messages[-1] if user_messages else state["messages"][-1]
    last_text = last_user_msg.content if isinstance(last_user_msg.content, str) else ""

    # 1. ניתוח תמונה אם קיימת
    if image_path:
        print(f"🖼️ מפעיל ניתוח תמונה על הקובץ: {image_path}")
        analysis = await analyze_food_image(image_path, last_text)
    else:
        # 2. ניתוח טקסט רגיל
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
        system_prompt = (
            "אתה מומחה תזונה לזיהוי והערכת ערכים תזונתיים.\n"
            "זהה את כל המאכלים והמשקאות שצוינו בהודעה, העמד משקל משוער בגרמים, "
            "וחשב את הקלוריות לכל פריט ולסך כל הארוחה."
        )
        structured_llm = llm.with_structured_output(MealAnalysis)
        analysis: MealAnalysis = await structured_llm.ainvoke([
            SystemMessage(content=system_prompt),
            last_user_msg
        ])

    items_summary = []
    total_calories = 0

    # 3. ניסיון דיוק נוסף בעזרת Open Food Facts לכל פריט
    for item in analysis.items:
        api_data = search_food_product(item.name)
        if api_data and item.estimated_weight_g > 0:
            exact_cals = int((api_data["calories_per_100g"] * item.estimated_weight_g) / 100)
            items_summary.append(
                f"• {item.name} (~{item.estimated_weight_g} גרם) [מקור: OpenFoodFacts]: {exact_cals} קק\"ל")
            total_calories += exact_cals
        else:
            items_summary.append(f"• {item.name} (~{item.estimated_weight_g} גרם): {item.calories} קק\"ל")
            total_calories += item.calories

    if total_calories == 0 and analysis.total_calories > 0:
        total_calories = analysis.total_calories

    current_consumed = state.get("consumed_today", 0)
    new_consumed = current_consumed + total_calories

    target = state.get("target_calories", 0)
    remaining = target - new_consumed if target > 0 else 0

    items_text = "\n".join(items_summary) if items_summary else "• לא זוהו פריטים מוגדרים."
    summary_text = (
        f"הארוחה נרשמה בהצלחה ביומן: 🍽️\n\n"
        f"{items_text}\n\n"
        f"🔥 **סך הכל ארוחה זו:** {total_calories} קלוריות.\n"
        f"📊 **סה\"כ נצרך היום:** {new_consumed} קלוריות.\n"
        f"🎯 **נותר ליעד הגירעון:** {remaining} קלוריות."
    )

    return {
        "messages": [AIMessage(content=summary_text, name="FoodAnalyzer")],
        "consumed_today": new_consumed,
        "current_image_path": None  # איפוס נתיב התמונה לאחר הניתוח
    }