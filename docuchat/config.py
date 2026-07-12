"""
Config — loads settings from environment / .env.

Keeps all the "where do secrets and knobs come from" logic in one place so the
rest of the code never touches os.environ directly. Same pattern as the sibling
rag-eval-harness project: one dataclass, one loader, no secrets in code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Config:
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    http_proxy: str = ""
    https_proxy: str = ""
    embedding_model: str = "all-MiniLM-L6-v2"

    @property
    def proxies(self) -> dict[str, str] | None:
        """Proxy dict for httpx, or None if no proxy is configured.

        httpx expects scheme-keyed mounts ("http://" / "https://"), which is
        how we route Groq traffic through a corporate proxy when one is set.
        """
        p: dict[str, str] = {}
        if self.http_proxy:
            p["http://"] = self.http_proxy
        if self.https_proxy:
            p["https://"] = self.https_proxy
        return p or None

    @property
    def generation_enabled(self) -> bool:
        """True when we have a key and can actually call Groq for an answer.

        When False, the RAG pipeline still retrieves and cites chunks — it just
        returns them with a note that LLM generation is disabled.
        """
        return bool(self.groq_api_key)


def load_config() -> Config:
    """
    Load config from environment variables, populating from a local .env first
    if python-dotenv is installed. Never hard-codes secrets.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv()  # reads .env in cwd if present; no-op otherwise
    except ImportError:
        pass  # dotenv is optional; env vars still work without it

    return Config(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        http_proxy=os.getenv("HTTP_PROXY", os.getenv("http_proxy", "")),
        https_proxy=os.getenv("HTTPS_PROXY", os.getenv("https_proxy", "")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    )
