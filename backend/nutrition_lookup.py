import re
import pandas as pd
from sqlalchemy import text
from backend.db.database import connect_database

engine = connect_database()

NUTRIENTS = [
    "calories_kcal",
    "protein_g",
    "carbs_g",
    "fat_g",
    "fiber_g",
    "sugar_g",
    "sodium_mg"
]

def get_food(food_name):
    query = text("""
        SELECT *
        FROM nutrition
        WHERE LOWER(food_name)=LOWER(:food_name)
    """)

    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"food_name": food_name})

    return df


def parse_base_serving(serving_str):
    """
    100 g -> ('weight',100)

    1 piece (~40 g) -> ('count',1)

    1 cup (150 ml) -> ('count',1)
    """

    match = re.match(r"([\d.]+)\s*g\b", serving_str)

    if match:
        return "weight", float(match.group(1))

    return "count", 1.0


def get_serving_type(food_name):

    df = get_food(food_name)

    if df.empty:
        return None

    row = df.iloc[0]

    unit_type, base_amount = parse_base_serving(
        row["serving_size"]
    )

    return {

        "unit_type": unit_type,

        "base_serving": row["serving_size"]

    }


def fetch_nutrition(food_name, quantity=None):

    df = get_food(food_name)

    if df.empty:

        return {

            "error": f"{food_name} not found."

        }

    row = df.iloc[0]

    unit_type, base_amount = parse_base_serving(
        row["serving_size"]
    )

    if quantity is None:

        scale = 1.0

        display_serving = row["serving_size"]

    else:

        scale = quantity / base_amount

        if unit_type == "weight":

            display_serving = f"{quantity} g"

        else:

            display_serving = f"{quantity} x {row['serving_size']}"

    result = {

        "food_name": row["food_name"],

        "serving": display_serving,

        "source": row["source_website"]

    }

    for nutrient in NUTRIENTS:

        result[nutrient] = round(

            float(row[nutrient]) * scale,

            1

        )
    return result

print(fetch_nutrition("chai", 2))