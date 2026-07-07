# Medical AI Chatbot using Retrieval-Augmented Generation (RAG)

## Overview

Medical AI Chatbot is a domain-specific conversational AI system designed to provide accurate, reliable, and context-aware medical information. Unlike traditional Large Language Models (LLMs) that may generate hallucinated or factually incorrect responses, this system employs Retrieval-Augmented Generation (RAG) to ground every answer in verified medical documents.

The project combines semantic search, vector databases, and modern language models to create a trustworthy healthcare assistant capable of answering medical queries using evidence-based information.

---

## Problem Statement

Large Language Models possess impressive language understanding capabilities but often generate responses that sound convincing even when they are incorrect. In healthcare applications, such hallucinations can lead to misinformation and potentially dangerous outcomes.

This project addresses these challenges by:

* Reducing hallucinations through document-grounded responses.
* Providing evidence-based medical information.
* Retrieving relevant medical context before answer generation.
* Improving transparency and trustworthiness of AI-generated responses.

---

## Key Features

* Retrieval-Augmented Generation (RAG) architecture.
* Semantic document search using vector embeddings.
* Hybrid retrieval for improved relevance.
* Medical knowledge grounding from trusted documents.
* Conversational question-answering interface.
* Source-aware response generation.
* Streamlit-based interactive user interface.
* Modular and scalable architecture.

---

## System Architecture

The workflow follows these stages:

1. User submits a medical query.
2. Query is converted into dense vector embeddings.
3. Relevant document chunks are retrieved from ChromaDB.
4. Retrieved context is combined with the user query.
5. Prompt is constructed using LangChain.
6. LLM generates a response grounded in retrieved evidence.
7. Final answer is displayed to the user.

---

## Tech Stack

### Frontend

* Streamlit

### Backend

* Python

### LLM Framework

* LangChain

### Vector Database

* ChromaDB

### Embedding Model

* Qwen Embeddings (Hugging Face Transformers)

### Language Model

* Large Language Model (LLM)

### Environment Management

* Python Virtual Environment
* dotenv

---

## Project Structure

```text
medical-rag-chatbot/
│
├── app.py
│
├── ingestion/
│   ├── embedder.py
│   └── document_loader.py
│
├── retrieval/
│   ├── vector_store.py
│   └── retriever.py
│
├── generation/
│   ├── llm.py
│   ├── prompt.py
│   └── rag_chain.py
│
├── utils/
│   └── logger.py
│
├── data/
│   └── medical_documents/
│
├── chroma_db/
│
├── .env
├── requirements.txt
└── README.md
```

---

## Retrieval Pipeline

### Dense Retrieval (Vector Search)

The system utilizes dense vector embeddings generated using the Qwen embedding model.

Advantages:

* Captures semantic meaning beyond keyword matching.
* Handles synonyms and paraphrased queries.
* Improves retrieval quality for medical questions.
* Provides contextually relevant document retrieval.

### Vector Database

ChromaDB stores document embeddings and enables efficient similarity search.

Benefits:

* Fast retrieval.
* Persistent storage.
* Scalable architecture.
* Easy integration with LangChain.

---

## Prompt Engineering

A carefully designed prompt template ensures that:

* Responses are generated only from retrieved context.
* Unsupported claims are avoided.
* Medical information remains factual and grounded.
* Hallucination risk is minimized.

---

## Hallucination Mitigation

Healthcare applications require high factual accuracy. To reduce hallucinations, the system:

* Uses Retrieval-Augmented Generation.
* Grounds responses in trusted medical documents.
* Restricts generation to retrieved context.
* Avoids unsupported medical recommendations.
* Encourages evidence-based answering.

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/medical-rag-chatbot.git
cd medical-rag-chatbot
```

### Install UV

```bash
pip install uv
```

Or follow the official installation instructions for UV.

### Create Environment and Install Dependencies

```bash
uv sync
```

This command automatically creates the virtual environment and installs all dependencies defined in `pyproject.toml`.

### Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key
```

### Run the Application

```bash
uv run streamlit run app.py
```

---

## Dependency Management

This project uses **UV**, a modern Python package and environment manager, for dependency resolution and reproducible environments.

Common commands:

```bash
# Install dependencies
uv sync

# Add a new dependency
uv add package_name

# Add a development dependency
uv add --dev package_name

# Run application
uv run streamlit run app.py

# Run Python scripts
uv run python script.py
```

The application will launch in your browser and allow users to interact with the Medical AI Assistant.

---

## Future Enhancements

* Hybrid retrieval (Dense + BM25).
* Medical citation support.
* Conversation memory.
* Multi-document knowledge bases.
* Clinical report summarization.
* Voice-based interaction.
* Multi-language support.
* Medical image understanding.

---

## Use Cases

* Medical information assistance.
* Symptom-related information retrieval.
* Healthcare education.
* Medical document exploration.
* Research support.
* Knowledge-grounded question answering.

---

## Disclaimer

This project is intended for educational and research purposes only. It does not replace professional medical advice, diagnosis, or treatment. Users should always consult qualified healthcare professionals for medical concerns.

---

## Author

**Subham Sahu**

Medical AI Chatbot using Retrieval-Augmented Generation (RAG)
