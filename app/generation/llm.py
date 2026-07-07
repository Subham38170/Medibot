from langchain_groq import ChatGroq
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_ollama import ChatOllama
from utils.logger import get_logger
from dotenv import load_dotenv
import os

load_dotenv()




logger = get_logger('LLM_Service')


class LLMService:
    def __init__(
        self,
        provider: str = 'groq',
        model: str = "openai/gpt-oss-20b",
        temperature: float = 0.7,
        api_key: str | None = None
    ) -> None:
        self.provider = provider.lower()
        self.temperature = temperature
        self.model = model
        self.api_key = api_key


        if self.provider in ["groq", "huggingface"] and not self.api_key:
            logger.error(
                f"API Key is not available for provider '{self.provider}'"
            )
            raise ValueError(
                f"API Key is not available for provider '{self.provider}'"
            )
        
        self.llm = self._load_llm()



    def _load_llm(self):
        if self.provider == 'groq':
            
            logger.info(
                f'Initializing Groq Model : {self.model}'
            ) 
            return ChatGroq(
                model=self.model,
                temperature=self.temperature,
                api_key=self.api_key
            )
        
        elif self.provider == 'huggingface':
            logger.info(
                f"Initializing HuggingFace model: {self.model}"
            )

            endpoint = HuggingFaceEndpoint(
                repo_id=self.model,
                huggingfacehub_api_token=self.api_key,
                task="text-generation",
                temperature=self.temperature
            )
            return ChatHuggingFace(llm = endpoint)

            return ChatHuggingFace(llm=endpoint)
        

        elif self.provider == 'ollama':
            logger.info(
                f'Initializing Ollama model : {self.model}'
            )

            return ChatOllama(
                model=self.model,
                temperature=0,
            )
        

        logger.error(
            f"Unsupported provider: {self.provider}"
        )
        raise ValueError(
            f"Unsupported provider: {self.provider}"
        )