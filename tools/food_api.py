# tools/food_api.py
import requests

def search_food_product(query: str) -> dict | None:
    """
    מחפש מוצר מזון ב-Open Food Facts ומחזיר קלוריות ל-100 גרם ושם מוצר.
    """
    url = "https://world.openfoodfacts.org/cgi/search.pl"
    params = {
        "search_terms": query,
        "search_simple": 1,
        "action": "process",
        "json": 1,
        "page_size": 3
    }
    headers = {
        "User-Agent": "CalorieTrackerAgent - Python - Version 1.0"
    }

    try:
        response = requests.get(url, params=params, headers=headers, timeout=5)
        if response.status_code == 200:
            data = response.json()
            products = data.get("products", [])
            for prod in products:
                nutriments = prod.get("nutriments", {})
                # ניסיון לחלץ קלוריות ל-100 גרם
                calories = nutriments.get("energy-kcal_100g") or nutriments.get("energy-kcal")
                if calories:
                    product_name = prod.get("product_name") or prod.get("product_name_he") or query
                    return {
                        "name": product_name,
                        "calories_per_100g": float(calories)
                    }
    except Exception as e:
        print(f"⚠️ [OpenFoodFacts]: שגיאה בחיפוש מוצר '{query}': {e}")

    return None