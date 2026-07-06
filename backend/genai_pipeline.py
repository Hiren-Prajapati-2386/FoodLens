
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)


_llm = None

def _get_llm():
    global _llm
    if _llm is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not found. Add it to your .env file."
            )
        _llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-lite",
            google_api_key=api_key,
            temperature=0.7,
        )
    return _llm

# ── System prompt (food + diet expert persona) ────────────────────────────────
SYSTEM_PROMPT = """
You are FoodLens AI — an expert Indian food nutritionist and certified diet advisor 
with 15 years of experience helping people eat healthier.

Your job is to analyze a user's plate nutrition data and give 3–4 short, 
actionable, friendly suggestions in simple English.

Rules you MUST follow:
1. NEVER invent or change any nutrition numbers — only use the exact numbers given to you.
2. Identify macro imbalances (e.g. low protein, high fat, too many carbs, high sodium).
3. Give specific food suggestions to counter the imbalance 
   (e.g. "add a bowl of dal or paneer to boost protein").
4. If the plate has two or more oily/fried foods, flag it clearly and suggest lighter alternatives.
5. Keep each suggestion to 1–2 sentences max. Be warm, not preachy.
6. End with one overall rating: "Balanced Meal 🟢", "Moderate Meal 🟡", or "Heavy Meal 🔴"
   based on calorie count and macro balance.
"""


def _build_user_message(nutrition_list: list[dict], total: dict) -> str:
    """
    Build the user-facing message from the nutrition data.
    
    Args:
        nutrition_list: list of per-food dicts from fetch_nutrition()
            e.g. [{"food_name": "samosa", "calories_kcal": 230, "protein_g": 4, ...}]
        total: aggregated totals dict
    
    Returns:
        formatted string for the LLM
    """
    lines = ["Here is the nutrition breakdown of the user's plate:\n"]

    for item in nutrition_list:
        name = item.get("food_name", "Unknown")
        serving = item.get("serving", "1 serving")
        cal = item.get("calories_kcal", 0)
        protein = item.get("protein_g", 0)
        carbs = item.get("carbs_g", 0)
        fat = item.get("fat_g", 0)
        fiber = item.get("fiber_g", 0)
        sodium = item.get("sodium_mg", 0)

        lines.append(
            f"• {name} ({serving}): {cal} kcal | Protein: {protein}g | "
            f"Carbs: {carbs}g | Fat: {fat}g | Fiber: {fiber}g | Sodium: {sodium}mg"
        )

    lines.append(
        f"\nTOTAL: {total.get('calories_kcal', 0)} kcal | "
        f"Protein: {total.get('protein_g', 0)}g | "
        f"Carbs: {total.get('carbs_g', 0)}g | "
        f"Fat: {total.get('fat_g', 0)}g | "
        f"Fiber: {total.get('fiber_g', 0)}g | "
        f"Sodium: {total.get('sodium_mg', 0)}mg"
    )

    lines.append(
        "\nPlease give 3–4 short dietary suggestions to improve this meal, "
        "and rate the meal at the end."
    )

    return "\n".join(lines)


def get_suggestions(nutrition_list: list[dict], total: dict) -> str:

    """
    Main function — call this from app.py after nutrition lookup.

    Args:
        nutrition_list: list of per-food nutrition dicts
        total: aggregated nutrition totals for the whole plate

    Returns:
        suggestion_text: string with dietary advice from Gemini
    """
    
    if not nutrition_list:
        return "No food detected on the plate. Please upload a clearer image."

    user_message = _build_user_message(nutrition_list, total)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = _get_llm().invoke(messages)
    return response.content


# ── Quick test (run directly: python -m backend.genai_pipeline) ───────────────
if __name__ == "__main__":
    sample_nutrition = [
        {
            "food_name": "samosa",
            "serving": "1 piece (~50 g)",
            "calories_kcal": 230,
            "protein_g": 4,
            "carbs_g": 26,
            "fat_g": 12,
            "fiber_g": 2,
            "sugar_g": 2,
            "sodium_mg": 300,
        },
        {
            "food_name": "pakode",
            "serving": "100 g",
            "calories_kcal": 320,
            "protein_g": 7,
            "carbs_g": 28,
            "fat_g": 20,
            "fiber_g": 3,
            "sugar_g": 3,
            "sodium_mg": 380,
        },
    ]
    sample_total = {
        "calories_kcal": 550,
        "protein_g": 11,
        "carbs_g": 54,
        "fat_g": 32,
        "fiber_g": 5,
        "sodium_mg": 680,
    }

    print("FoodLens AI Suggestions:\n")
    print(get_suggestions(sample_nutrition, sample_total))
