from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

load_dotenv()


def connect_database():
    DB_USER = "postgres"  
    DB_PASSWORD = "postgres123" 


    database_url = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@localhost:5432/foodlens"

    engine = create_engine(database_url)

    return engine

