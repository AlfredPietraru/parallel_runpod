from dotenv import load_dotenv
import os
load_dotenv()

class Settings:
    def __init__(self):
        self.runpod_key = os.getenv("RUNPOD_API_KEY")

settings = Settings()