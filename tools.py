import requests
from langchain_core.tools import tool


@tool
def search_open_food_facts(product_name: str) -> str:
    """
    מבצע חיפוש בבסיס הנתונים החינמי של Open Food Facts לפי שם מוצר או מותג,
     ומחזיר את הערכים התזונתיים המדויקים ל-100 גרם.
    """
    print(f"\n🔍 [Tool - Open Food Facts]: מחפש ברשת את המוצר: '{product_name}'...")

    url = "https://world.openfoodfacts.org/cgi/search.pl"
    params = {
        "search_terms": product_name,
        "search_simple": 1,
        "action": "process",
        "json": 1,
        "page_size": 3
    }
    headers = {
        "User-Agent": "CalorieTrackerApp - Python/LangChain"
    }

    try:
        response = requests.get(url, params=params, headers=headers, timeout=5)
        data = response.json()

        products = data.get("products", [])
        if not products:
            return f"לא נמצאו תוצאות מדויקות במאגר עבור '{product_name}'."

        first_prod = products[0]
        nutriments = first_prod.get("nutriments", {})

        product_title = first_prod.get("product_name", product_name)
        calories = nutriments.get("energy-kcal_100g", nutriments.get("energy-kcal_value", "לא ידוע"))
        proteins = nutriments.get("proteins_100g", 0)
        carbs = nutriments.get("carbohydrates_100g", 0)
        fat = nutriments.get("fat_100g", 0)

        result = (
            f"תוצאות מאגר עבור '{product_title}':\n"
            f"• קלוריות ל-100 גרם: {calories} קלוריות\n"
            f"• חלבון: {proteins}ג' | פחמימות: {carbs}ג' | שומן: {fat}ג'"
        )
        print(result)
        return result

    except Exception as e:
        return f"שגיאה בפנייה למאגר המזון: {e}"