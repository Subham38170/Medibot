import os
import streamlit as st
from dotenv import load_dotenv

from generation.llm import LLMService
from generation.prompt import PromptService
from generation.rag_chain import RAGChain
from ingestion.embedder import HuggingfaceEmbeddingsService
from retrieval.vector_store import VectorStoreService
from utils.logger import get_logger

load_dotenv()

logger = get_logger('MAIN')

st.set_page_config(
    page_title="Medical RAG Assistant",
    page_icon="🩺",
    layout="wide"
)

if 'messages' not in st.session_state:
    st.session_state.messages = []



@st.cache_resource
def initializing_rag_chain() -> RAGChain:
    logger.info('Loading Embedding Model')

    embedding_service = HuggingfaceEmbeddingsService(model=os.getenv('EMBEDDING_MODEL'))

    logger.info('Loading Vector store')

    retriever = VectorStoreService(
        persist_directory=os.getenv('VECTOR_DB_PATH'),
        embedding_function=embedding_service.get_embedding_function()    
    )

    logger.info('Loading LLM')

    llmService = LLMService(
        api_key=os.environ['GROQ_API_KEY']
    )

    logger.info('Loading Prompt')

    promptService = PromptService()

    logger.info('Creating RAG Chain')

    return RAGChain(
        llmService=llmService,
        promptService=promptService,
        retriever=retriever
    )


rag_chain = initializing_rag_chain()


st.title("🩺 Medical RAG Assistant")

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])


question = st.chat_input(
    'Ask a medical question...'
)

if question:
    st.session_state.messages.append(
        {
            'role' : 'user',
            'content' : question
        }
    )

    with st.chat_message('user'):
        st.markdown(question)
    
    with st.chat_message('assistant'):
        with st.spinner('Thinking'):
            chat_history = "\n".join(
                            f"{msg['role'].upper()}: {msg['content']}"
                                for msg in st.session_state.messages[-6:]
                        )
            response = rag_chain.invoke({
                                                "input": question,
                                                "chat_history": chat_history
                                            })

            st.markdown(response['answer'])
    
    st.session_state.messages.append(
        {
            'role' : 'assistant',
            'content' : response['answer']
        }
    )