# agents/food_analyzer.py
import os
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import base64
from PIL import Image
from states import CalorieTrackerState, MealAnalysis


def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


async def food_analyzer_node(state: CalorieTrackerState):
    print("\n🍏 [Food Analyzer]: מנתח את הארוחה שלכם...")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
    system_prompt = "אתה תזונאי מומחה. תפקידך לנתח את המאכלים, להעריך משקלים ולחשב ערכים תזונתיים."

    user_message = state["messages"][-1].content
    content_list = [{"type": "text", "text": f"{system_prompt}\n\nקלט המשתמש: {user_message}"}]

    # בדיקת קיומה של תמונה ב-State והמרתה ל-Data URI מאובטח
    if state.get("current_image_path") and os.path.exists(state["current_image_path"]):
        try:
            img_path = state["current_image_path"]
            # חילוץ הסיוומת (jpg, png וכו') כדי להגדיר את ה-MIME type הנכון
            ext = os.path.splitext(img_path)[1].lower().replace('.', '')
            if ext == 'jpg': ext = 'jpeg'

            # המרת הקובץ לטקסט מובנה
            base64_image = encode_image_to_base64(img_path)

            # בניית ה-Data URI בדיוק כמו ש-Gemini דורש עכשיו באבטחה החדשה
            data_uri = f"data:image/{ext};base64,{base64_image}"

            content_list.append({
                "type": "image_url",
                "image_url": data_uri
            })
            print("📸 התמונה הומרה בהצלחה לפורמט Base64 מאובטח.")
        except Exception as e:
            print(f"❌ שגיאה בעיבוד התמונה ל-Base64: {e}")

    structured_llm = llm.with_structured_output(MealAnalysis)
    analysis_result = await structured_llm.ainvoke([HumanMessage(content=content_list)])

    summary_text = f"ארוחה נרשמה בהצלחה ביומן:\n"
    for item in analysis_result.items:
        summary_text += f"• {item.name} -> {item.calories} קלוריות\n"
    summary_text += f"\n🔥 **סך הכל ארוחה:** {analysis_result.total_calories} קלוריות."

    new_consumed = state["consumed_today"] + analysis_result.total_calories

    if state["target_calories"] > 0:
        remaining = state["target_calories"] - new_consumed
        summary_text += f"\n📊 נשאר לך לצרוך היום כדי לעמוד בגירעון: **{remaining}** קלוריות."

    return {
        "messages": [AIMessage(content=summary_text)],
        "consumed_today": new_consumed,
        "current_image_path": None,
        "next_agent": "FINISH"
    }