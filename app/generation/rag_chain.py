from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_huggingface import ChatHuggingFace
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from utils.logger import get_logger
from dotenv import load_dotenv
from generation.prompt import PromptService
from generation.llm import LLMService
from retrieval.vector_store import VectorStoreService
import os
load_dotenv()

logger = get_logger('RAG_CHAIN')


class RAGChain:
    def __init__(
        self,
        retriever: VectorStoreService,
        llmService: LLMService,
        promptService: PromptService

    ) -> None:
        logger.info('Initializing RAG Chain')

        self.__llm = llmService._load_llm()

   


        self.chain = self.__build_chain(
            retriever=retriever.get_retriever(),
            promptService=promptService
        )
        

        logger.info('RAG Chain Initialized Sucessfully')


    @staticmethod
    def _format_docs(
        docs: list[Document]
    ) -> str:

        return "\n\n".join(
            doc.page_content
            for doc in docs
        )
    
    def __build_chain(
        self,
        retriever: EnsembleRetriever,
        promptService: PromptService
    ):

        history_aware_retriever = create_history_aware_retriever(
            llm=self.__llm,
            retriever=retriever,
            prompt=promptService.get_context_prompt()
        )
        stuff_chain = create_stuff_documents_chain(

            llm = self.__llm,
            prompt=promptService.get_gen_prompt()
        )
        rag_chain = create_retrieval_chain(
            retriever=history_aware_retriever,
            combine_docs_chain=stuff_chain
        )
        return  rag_chain 
    

    def invoke(self,inputs: dict)-> str:

        try:
            logger.info(
                f"Started generating response"
            )

            
            response: str = self.chain.invoke(inputs)

            logger.info("Response generated successfully")

            return response

        except Exception as e:

            logger.error(
                f"Error while generating response: {str(e)}"
            )

            raise





