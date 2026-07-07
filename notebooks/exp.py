from app.ingestion.embedder import HuggingfaceEmbeddingsService
from app.retrieval.vector_store import VectorStoreService
from dotenv import load_dotenv
import os

load_dotenv()

emb_function = HuggingfaceEmbeddingsService(
    model=os.getenv('EMBEDDING_MODEL')
)

retriever = VectorStoreService(
    persist_directory=os.getenv('VECTOR_DB_PATH'),
    embedding_function=emb_function
).get_retriever()


print(retriever.invoke('What is asthma and how are acute asthma attacks managed ?'))

