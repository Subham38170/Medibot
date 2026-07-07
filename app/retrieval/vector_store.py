from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from typing import List
from utils.logger import get_logger


logger = get_logger('Vectorestore_Service')



class VectorStoreService:
    def __init__(
        self,
        persist_directory: str,
        embedding_function
    ):
        
        self.__persist_directory = persist_directory
        self.__embedding_function =  embedding_function


    def create_vector_store(
        self,
        docs: List[Document]
    ) -> Chroma:
        try:
            logger.info('Creating Vector Store')
            
            vector_store = Chroma.from_documents(
                documents=docs,
                embedding=self.__embedding_function,
                persist_directory=self.__persist_directory,
                
            )
            logger.info(
                f"Successfully stored {len(docs)} chunks"
            )

            return vector_store
        except Exception as e:
            logger.exception(
                "Failed to create vector store"
            )
            raise


    def __load_vector_store(self) ->Chroma:
        try:
            logger.info('Loading vector store')
            
            vector_store = Chroma(
                persist_directory=self.__persist_directory,
                embedding_function=self.__embedding_function
            )
            logger.info(
                "Successfully loaded vector store"
            )

            return vector_store
        except Exception as e:
            logger.exception('Failed to load vector store')

            raise
    def __create_bm25_retriever(
            self,
            docs: List[Document]
        ):
        return BM25Retriever.from_documents(docs)

    def get_retriever(
        self,
        search_type: str = 'similarity',
        k: int = 5
    ):
        
        vector_store = self.__load_vector_store()

        logger.info('Loading documents from vector store')

        data = vector_store.get()

        docs = [
            Document(
                page_content=text
            )
            for text in data['documents']
        ]
        logger.info('Initializing.. vectore store retriever(Dense)')


        vec_retriever = vector_store.as_retriever(
            search_type = search_type,
            search_kwargs = {'k':k}
        )
        logger.info('Initializing..  BM25 retriever(Sparse)')

        bm25_retriever = self.__create_bm25_retriever(docs)

        hybrid_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever,vec_retriever],
            weights=[0.4,0.6]
        )
        logger.info('Successfully build Hybrid Retriever')
        return hybrid_retriever

    

    def add_docs(self,docs: List[Document]):
        try:
            logger.info('Loading vector store')

            vector_store = self.__load_vector_store()
            logger.info('Adding documents into vector store')
            vector_store.add_documents(docs)
            logger.info('Sucessfully add documents into vectorstore')
        except Exception as e:
            logger.exception(f'Error : {e}')

            raise
