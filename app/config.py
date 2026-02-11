import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
    HF_TOKEN = os.getenv("HF_TOKEN")

settings = Settings()
