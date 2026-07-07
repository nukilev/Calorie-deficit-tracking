from typing import Annotated, Literal, TypedDict, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage

# סכמה עבור פרופיל המשתמש
class UserProfileSchema(BaseModel):
    age: int = Field(description="גיל המשתמש בשנים")
    gender: Literal["male", "female"] = Field(description="מגדר המשתמש - male או female")
    height_cm: int = Field(description="גובה המשתמש בסנטימטרים")
    weight_kg: float = Field(description="משקל המשתמש הנוכחי בקילוגרמים")
    activity_level: Literal["sedentary", "lightly_active", "moderately_active", "very_active"] = Field(
        description="רמת פעילות: sedentary, lightly_active, moderately_active, very_active"
    )

# סכמות עבור ניתוח המזון
class FoodItem(BaseModel):
    name: str = Field(description="שם מאכל או רכיב")
    estimated_weight_g: int = Field(description="משקל משוער בגרמים")
    calories: int = Field(description="קלוריות")

class MealAnalysis(BaseModel):
    items: list[FoodItem]
    total_calories: int
    confidence_explanation: str

# ה-State המרכזי של האפליקציה
class CalorieTrackerState(TypedDict):
    messages: Annotated[list[BaseMessage], lambda x, y: x + y]
    user_profile: Optional[dict]
    tdee: int
    target_calories: int
    consumed_today: int
    current_image_path: Optional[str]
    next_agent: str