from ingestion.embedder import OllamaEmbeddingsService,HuggingfaceEmbeddingsService
from ingestion.loaders import DocumentLoaderService
from retrieval.vector_store import VectorStoreService
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from utils.logger import get_logger
import os

load_dotenv()

logger = get_logger("Ingest_Service")

class IngestService:
    def __init__(self) -> None:
        try:
            self.__embedding_model = os.getenv("EMBEDDING_MODEL")
            self.__data_path = os.getenv("DATA_PATH")
            self.__vector_db_path = os.getenv("VECTOR_DB_PATH")

            if not self.__embedding_model:
                raise ValueError(
                    "EMBEDDING_MODEL not found in environment variables."
                )

            if not self.__data_path:
                raise ValueError(
                    "DATA_PATH not found in environment variables."
                )

            if not self.__vector_db_path:
                raise ValueError(
                    "VECTOR_DB_PATH not found in environment variables."
                )

            if not os.path.exists(self.__data_path):
                raise FileNotFoundError(
                    f"Data directory does not exist: {self.__data_path}"
                )

            os.makedirs(
                self.__vector_db_path,
                exist_ok=True
            )

            self.__embedding_service = OllamaEmbeddingsService(
                model=self.__embedding_model
            )

            self.__document_loader = DocumentLoaderService(
                path=self.__data_path
            )

            self.__text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=int(os.getenv("CHUNK_SIZE", 1500)),
                chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 200))
            )

            self.__vector_store = VectorStoreService(
                persist_directory=self.__vector_db_path,
                embedding_function=self.__embedding_service.get_embedding_function()
            )

            logger.info(
                "Ingest Service initialized successfully."
            )

        except Exception:
            logger.exception(
                "Failed to initialize Ingest Service."
            )
            raise

    def ingest(self) -> int:
        try:
            logger.info("Starting ingestion process.")

            docs = self.__document_loader.load_documents()

            if not docs:
                logger.warning(
                    "No documents found for ingestion."
                )
                return 0

            chunks = self.__text_splitter.split_documents(docs)

            logger.info(f"Created {len(chunks)} chunks.")

            self.__vector_store.create_vector_store(
                chunks
            )

            logger.info("Successfully stored embeddings in vector store.")

            return len(chunks)

        except Exception:
            logger.exception("Failed during ingestion process.")
            raise



if __name__ == '__main__':
    ingest_service = IngestService()
    total_chunks = ingest_service.ingest()

    print(f"Successfully ingested {total_chunks} chunks.")