# tools/vision_tool.py
import os
import base64
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from states import MealAnalysis


def encode_image(image_path: str) -> str:
    """המרת קובץ תמונה למחרוזת Base64"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


async def analyze_food_image(image_path: str, text_description: str = "") -> MealAnalysis:
    """
    מנתח תמונת ארוחה ומחזיר רשימת פריטים, משקל משוער וסך קלוריות.
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    structured_llm = llm.with_structured_output(MealAnalysis)

    base64_image = encode_image(image_path)
    # זיהוי סיומת הקובץ
    ext = os.path.splitext(image_path)[1].lower().replace(".", "")
    mime_type = "image/jpeg" if ext in ["jpg", "jpeg"] else f"image/{ext}"

    system_prompt = (
        "אתה מומחה תזונה לזיהוי מאכלים מתמונות.\n"
        "זהה את כל המאכלים והמשקאות בצלחת/בתמונה, הערך את משקלם בגרמים, "
        "וחשב את הקלוריות לכל פריט ולסך כל הארוחה."
    )

    image_content = {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}
    }

    text_content = {
        "type": "text",
        "text": text_description if text_description else "זהה והערך את הקלוריות של המזון בתמונה."
    }

    user_message = HumanMessage(content=[text_content, image_content])

    analysis: MealAnalysis = await structured_llm.ainvoke([
        SystemMessage(content=system_prompt),
        user_message
    ])

    return analysis