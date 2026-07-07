from langchain_community.document_loaders import (
    DirectoryLoader,
    UnstructuredPDFLoader,
    UnstructuredWordDocumentLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    PyPDFLoader
)
from langchain_core.documents import Document
from typing import List
from utils.logger import get_logger

logger =get_logger('Document_Loading_Service')

class DocumentLoaderService:
    def __init__(self,path: str) -> None:
        self.__pdf_dir_loader = DirectoryLoader(
            path=path,
            glob='**/*.pdf',
            loader_cls=PyPDFLoader
        )

        self.__doc_dir_loader = DirectoryLoader(
            path=path,
            glob='**/*.docx',
            loader_cls=UnstructuredWordDocumentLoader
        )

        self.__text_dir_loader = DirectoryLoader(
            path=path,
            glob='**/*.txt',
            loader_cls=TextLoader
        )
        self.__md_dir_loader = DirectoryLoader(
            path=path,
            glob='**/*.md',
            loader_cls= UnstructuredMarkdownLoader
        )


    def load_documents(self) -> List[Document]:
        docs = []
        logger.info('Started document loading')
        docs.extend(self._load(self.__pdf_dir_loader, "PDF"))
        docs.extend(self._load(self.__doc_dir_loader, "DOCX"))
        docs.extend(self._load(self.__text_dir_loader, "TEXT"))
        docs.extend(self._load(self.__md_dir_loader, "MARKDOWN"))

        logger.info('Successfully loaded all documents.')
        return docs
    
    def _load(self, loader, file_type: str) -> List[Document]:
        try:
            logger.info(f"Loading {file_type} files")

            docs = loader.load()

            logger.info(
                f"Loaded {len(docs)} {file_type} documents"
            )

            return docs

        except Exception as e:
            logger.exception(
                f"Failed loading {file_type} files: {e}"
            )
            return []
    

class DocumentWithOCRLoaderService:
    def __init__(self,path: str) -> None:
        self.__pdf_dir_loader = DirectoryLoader(
            path=path,
            glob='**/*.pdf',
            loader_cls=UnstructuredPDFLoader
        )

        self.__doc_dir_loader = DirectoryLoader(
            path=path,
            glob='**/*.docx',
            loader_cls=UnstructuredWordDocumentLoader
        )

        self.__text_dir_loader = DirectoryLoader(
            path=path,
            glob='**/*.txt',
            loader_cls=TextLoader
        )
        self.__md_dir_loader = DirectoryLoader(
            path=path,
            glob='**/*.md',
            loader_cls= UnstructuredMarkdownLoader
        )


    def load_documents(self) -> List[Document]:
        docs = []
        logger.info('Started document loading with OCR')
        docs.extend(self._load(self.__pdf_dir_loader, "PDF"))
        docs.extend(self._load(self.__doc_dir_loader, "DOCX"))
        docs.extend(self._load(self.__text_dir_loader, "TEXT"))
        docs.extend(self._load(self.__md_dir_loader, "MARKDOWN"))

        logger.info('Successfully loaded all documents using OCR.')
        return docs
    
    def _load(self, loader, file_type: str) -> List[Document]:
        try:
            logger.info(f"Loading {file_type} files with OCR")

            docs = loader.load()

            logger.info(
                f"Loaded {len(docs)} {file_type} documents using OCR"
            )

            return docs

        except Exception as e:
            logger.exception(
                f"Failed loading {file_type} files: {e} with OCR"
            )
            return []