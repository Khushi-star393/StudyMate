
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Settings:
    ibm_api_key: str = os.getenv("IBM_API_KEY", "")
    ibm_project_id: str = os.getenv("IBM_PROJECT_ID", "")
    ibm_url: str = os.getenv("IBM_URL", "https://us-south.ml.cloud.ibm.com")
    model_id: str = os.getenv("MODEL_ID", "mistralai/mixtral-8x7b-instruct-v01")

    @property
    def is_watsonx_ready(self) -> bool:
        return all([self.ibm_api_key, self.ibm_project_id, self.ibm_url])

settings = Settings()
