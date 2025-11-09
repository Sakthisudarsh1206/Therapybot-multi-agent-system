import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    """Application configuration settings"""
    
    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    HF_TOKEN = os.getenv("HF_TOKEN")
    
    # Database
    DATABASE_PATH = os.getenv("DATABASE_PATH", "./data/therapy.db")
    
    # Vector Store
    VECTORSTORE_PATH = os.getenv("VECTORSTORE_PATH", "./data/vectorstore")
    
    # Dataset
    DATASET_NAME = "mpingale/mental-health-chat-dataset"
    
    # Model Configuration
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    GROQ_MODEL = "llama-3.3-70b-versatile"  # Groq Llama 3.3 70B (Latest)
    GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
    
    def validate(self):
        """Validate required settings"""
        if not self.GROQ_API_KEY or self.GROQ_API_KEY == "your_groq_api_key_here":
            raise ValueError("GROQ_API_KEY is not set in .env file")
        return True

settings = Settings()
