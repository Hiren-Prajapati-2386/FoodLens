CREATE TABLE IF NOT EXISTS nutrition (

    id SERIAL PRIMARY KEY,

    food_name VARCHAR(100) UNIQUE NOT NULL,

    serving_size TEXT NOT NULL,

    calories_kcal FLOAT,

    protein_g FLOAT,

    carbs_g FLOAT,

    fat_g FLOAT,

    fiber_g FLOAT,

    sugar_g FLOAT,

    sodium_mg FLOAT,

    source_website TEXT

);