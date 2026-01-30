"""Document loaders for various file formats."""

from typing import List
from pathlib import Path
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredPDFLoader,
    TextLoader,
    ArxivLoader,
)
from langchain_community.document_loaders.docx import UnstructuredWordDocumentLoader


class LoaderConfig(BaseModel):
    """Configuration for document loaders."""
    use_unstructured: bool = Field(default=True, description="Use unstructured library for PDFs")
    load_max_docs: int = Field(default=5, description="Max docs for ArxivLoader")


class DocumentLoader:
    """Document loader supporting multiple formats."""
    
    def __init__(self, config: LoaderConfig | None = None):
        self.config = config or LoaderConfig()
    
    def load_pdf(self, file_path: str | Path) -> List[Document]:
        """Load PDF documents."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if self.config.use_unstructured:
            loader = UnstructuredPDFLoader(str(path))
        else:
            loader = PyPDFLoader(str(path))
        
        return loader.load()
    
    def load_txt(self, file_path: str | Path) -> List[Document]:
        """Load text documents."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        loader = TextLoader(str(path))
        return loader.load()
    
    def load_docx(self, file_path: str | Path) -> List[Document]:
        """Load Word documents."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        loader = UnstructuredWordDocumentLoader(str(path))
        return loader.load()
    
    def load_arxiv(self, query: str, max_docs: int | None = None) -> List[Document]:
        """Load papers from Arxiv."""
        max_docs = max_docs or self.config.load_max_docs
        loader = ArxivLoader(
            query=query,
            load_max_docs=max_docs,
            doc_content_chars_max=None
        )
        return loader.get_summaries_as_docs()
    
    def load(self, source: str | Path, file_type: str | None = None) -> List[Document]:
        """Load documents from source, auto-detecting file type if not specified."""
        path = Path(source)
        
        # Auto-detect file type if not provided
        if file_type is None:
            if path.suffix.lower() == ".pdf":
                return self.load_pdf(path)
            elif path.suffix.lower() == ".txt":
                return self.load_txt(path)
            elif path.suffix.lower() in [".docx", ".doc"]:
                return self.load_docx(path)
            else:
                raise ValueError(f"Unsupported file type: {path.suffix}")
        
        # Use specified file type
        file_type = file_type.lower()
        if file_type == "pdf":
            return self.load_pdf(path)
        elif file_type == "txt":
            return self.load_txt(path)
        elif file_type in ["docx", "doc"]:
            return self.load_docx(path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
