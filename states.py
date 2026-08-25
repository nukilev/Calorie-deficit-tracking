# states.py
from typing import Annotated, Literal, TypedDict, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage

class UserProfileSchema(BaseModel):
    age: Optional[int] = Field(None, description="גיל המשתמש בשנים")
    gender: Optional[Literal["male", "female"]] = Field(None, description="מגדר המשתמש - male או female")
    height_cm: Optional[int] = Field(None, description="גובה בסנטימטרים")
    weight_kg: Optional[float] = Field(None, description="משקל בקילוגרמים")
    activity_level: Optional[Literal["sedentary", "lightly_active", "moderately_active", "very_active"]] = Field(
        None, description="רמת פעילות: sedentary, lightly_active, moderately_active, very_active"
    )

class FoodItem(BaseModel):
    name: str = Field(description="שם מאכל או רכיב")
    estimated_weight_g: int = Field(description="משקל משוער בגרמים")
    calories: int = Field(description="קלוריות")

class MealAnalysis(BaseModel):
    items: list[FoodItem] = Field(default_factory=list, description="רשימת המאכלים שזוהו")
    total_calories: int = Field(description="סך כל הקלוריות בארוחה")

class CalorieTrackerState(TypedDict):
    messages: Annotated[list[BaseMessage], lambda x, y: x + y]
    user_profile: Optional[dict]
    tdee: int
    target_calories: int
    consumed_today: int
    last_active_date: Optional[str]
    current_image_path: Optional[str]
    next_agent: str