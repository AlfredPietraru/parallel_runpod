from dotenv import load_dotenv
import os
load_dotenv()

class Settings:
    def __init__(self):
        self.runpod_key = os.getenv("RUNPOD_API_KEY")
        self.runpod_url = os.getenv("RUNPOD_URL", "https://rest.runpod.io/v1")

settings = Settings()