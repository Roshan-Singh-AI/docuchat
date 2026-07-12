"""DocuChat — chat with your PDFs (a focused, single-document RAG demo).

Public building blocks:
  - loader.load_text / load_pdf_bytes   : file -> plain text
  - chunker.chunk_text                  : text -> overlapping Chunks
  - index.build_index                   : Chunks -> retriever (embeddings or fallback)
  - rag.answer_question                 : question -> cited RAGAnswer
  - config.load_config                  : .env / env -> Config
"""

from .config import Config, load_config

__all__ = ["Config", "load_config"]
__version__ = "0.1.0"
