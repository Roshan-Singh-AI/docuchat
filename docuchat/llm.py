"""
LLM — the Groq client and the answer-generation call.

This is the ONLY module that talks to a paid API. It follows two rules from the
sibling rag-eval-harness project:

  1. Proxy support: the Groq SDK accepts a custom httpx client, which is how we
     route traffic through a corporate proxy when HTTP(S)_PROXY is configured.
  2. Graceful fallback: if there is no GROQ_API_KEY, we DON'T crash. The RAG
     layer still retrieves and cites chunks; generation is simply reported as
     disabled. A portfolio demo must run for whoever clones it, key or not.

The prompt is deliberately strict: answer ONLY from the provided context, and
cite the chunk numbers you used. That's what makes the answers defensible —
every claim can be traced back to a source passage.
"""

from __future__ import annotations

from .config import Config

# System prompt: force grounded, cited answers. Kept short so it's auditable.
_SYSTEM_PROMPT = (
    "You are DocuChat, a careful assistant that answers questions using ONLY "
    "the provided document excerpts. Rules:\n"
    "1. Use only the information in the CONTEXT. Do not use outside knowledge.\n"
    "2. Cite the source chunks you relied on, like [1] or [2][3], matching the "
    "numbers shown in the context.\n"
    "3. If the context does not contain the answer, say so plainly: "
    "\"I couldn't find that in the document.\" Do not guess.\n"
    "4. Be concise and factual."
)


def build_groq_client(cfg: Config):
    """Build a Groq client, routing through a proxy if one is configured.

    Raises ImportError if the `groq` package isn't installed — callers that
    want graceful degradation should check `cfg.generation_enabled` first.
    """
    from groq import Groq

    # The groq SDK accepts a custom httpx client; that's how we inject the proxy.
    if cfg.proxies:
        import httpx

        http_client = httpx.Client(proxies=cfg.proxies, timeout=60.0)
        return Groq(api_key=cfg.groq_api_key, http_client=http_client)
    return Groq(api_key=cfg.groq_api_key)


def _format_context(numbered_chunks: list[tuple[int, str]]) -> str:
    """Render retrieved chunks as a numbered block the model can cite.

    numbered_chunks is a list of (citation_number, chunk_text). The citation
    number is 1-based so it reads naturally in the answer ("[1]", "[2]").
    """
    blocks = [f"[{num}] {text}" for num, text in numbered_chunks]
    return "\n\n".join(blocks)


def generate_answer(
    cfg: Config,
    question: str,
    numbered_chunks: list[tuple[int, str]],
) -> str:
    """Ask Groq to answer `question` using only the numbered context chunks.

    Runs at temperature 0 for stable, reproducible answers. Assumes the caller
    has already confirmed generation is enabled (there's a key). If you're not
    sure, call `answer_or_fallback` in rag.py instead, which handles the no-key
    case for you.
    """
    client = build_groq_client(cfg)
    context = _format_context(numbered_chunks)
    user_prompt = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer using only the context above, and cite the chunk numbers you used."
    )
    resp = client.chat.completions.create(
        model=cfg.groq_model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()
