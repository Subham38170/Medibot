from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from typing import List
from utils.logger import get_logger
from dotenv import load_dotenv

load_dotenv()

logger = get_logger('Embedding_Service')



class HuggingfaceEmbeddingsService:
    def __init__(self,model: str) -> None:
        self.__model = HuggingFaceEmbeddings(
            model_name=model
        )

    def embed_documents(self, docs: List[Document]):
        try:
            logger.info("Started generating embeddings")

            result = self.__model.embed_documents(
                [doc.page_content for doc in docs]
            )

            logger.info(
                f"Successfully generated {len(result)} embeddings"
            )

            return result

        except Exception:
            logger.exception("Failed to generate embeddings")
            return []

    def embed_query(self, query: str):
        try:
            logger.info("Started generating query embedding")

            result = self.__model.embed_query(query)

            logger.info(
                "Successfully generated query embedding"
            )

            return result

        except Exception:
            logger.exception(
                "Failed to generate query embedding"
            )
            return None


    def get_embedding_function(self):
        return self.__model
    

class OllamaEmbeddingsService:
    def __init__(self,model: str) -> None:
        self.__model = OllamaEmbeddings(
            model=model
        )

    def embed_documents(self, docs: List[Document]):
        try:
            logger.info("Started generating embeddings")

            result = self.__model.embed_documents(
                [doc.page_content for doc in docs]
            )

            logger.info(
                f"Successfully generated {len(result)} embeddings"
            )

            return result

        except Exception:
            logger.exception("Failed to generate embeddings")
            return []

    def embed_query(self, query: str):
        try:
            logger.info("Started generating query embedding")

            result = self.__model.embed_query(query)

            logger.info(
                "Successfully generated query embedding"
            )

            return result

        except Exception:
            logger.exception(
                "Failed to generate query embedding"
            )
            return None


    def get_embedding_function(self):
        return self.__model



