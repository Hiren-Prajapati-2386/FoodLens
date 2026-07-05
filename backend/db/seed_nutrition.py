import database
import pandas as pd

engine = database.connect_database()

df  = pd.read_csv('backend/db/nutrition_db.csv')

df.to_sql('nutrition', 
          engine, 
          if_exists='append', 
          index=False)

print("✅ Nutrition data seeded successfully!")