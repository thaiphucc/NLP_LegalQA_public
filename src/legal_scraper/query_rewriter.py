"""Query rewriter for multi-turn conversation using LangChain.

Uses ChatPromptTemplate + MessagesPlaceholder to contextualize follow-up
questions based on conversation history. Supports three LLM backends via
a single ``ChatOpenAI`` class (works with any OpenAI-compatible endpoint):

  "local"      – Your ngrok / vLLM / Ollama endpoint
  "openrouter" – OpenRouter API
  "openai"     – OpenAI API

Environment variables:
    LLM_PROVIDER       : "local", "openrouter", or "openai"

    # local (any OpenAI-compatible server, including ngrok)
    LLM_BASE_URL       : Base URL (default: http://localhost:8000/v1)
    LLM_MODEL          : Model name (default: gemma-4)
    LLM_API_KEY        : API key if required (default: not-needed)

    # openrouter
    OPENROUTER_API_KEY : API key (required)
    OPENROUTER_MODEL   : Model (default: google/gemma-4-26b-a4b-it:free)
"""

from typing import List, Dict, Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models.chat_models import BaseChatModel

from legal_scraper.prompts import _REWRITE_SYSTEM_PROMPT
from legal_scraper.config import LLMConfig


# ---------------------------------------------------------------------------
# LLM Factory
# ---------------------------------------------------------------------------


def create_chat_llm(
    provider: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 256,
    **kwargs,
) -> BaseChatModel:
    """Create a LangChain ChatOpenAI instance for the configured provider.

    Both providers use ``ChatOpenAI`` — the only difference is ``base_url``
    and credentials.  Switching is a one-line ``.env`` change.

    Providers:
        ``"local"`` (default)
            Any OpenAI-compatible server: ngrok endpoint, vLLM, Ollama, etc.
            Reads ``LLM_BASE_URL``, ``LLM_MODEL``, ``LLM_API_KEY``.

        ``"openrouter"``
            OpenRouter API.  Reads ``OPENROUTER_API_KEY``, ``OPENROUTER_MODEL``.

    Args:
        provider: ``"local"`` or ``"openrouter"``. Falls back to env
            ``LLM_PROVIDER`` (default ``"local"``).
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        **kwargs: Extra keyword arguments forwarded to ``ChatOpenAI``.

    Returns:
        A ready-to-use LangChain chat model.
    """
    config = LLMConfig.from_env(provider)
    return ChatOpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        model=config.model,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Query Rewriter
# ---------------------------------------------------------------------------


class QueryRewriter:
    """Rewrites follow-up queries into standalone queries using chat history.

    Wraps a LangChain chain:  prompt → LLM → StrOutputParser.
    The prompt uses ``MessagesPlaceholder`` so chat history is injected
    natively as a list of ``HumanMessage`` / ``AIMessage``.

    Example::

        rewriter = QueryRewriter()
        history = [
            {"role": "user", "content": "vượt đèn đỏ xe máy phạt bao nhiêu"},
            {"role": "assistant", "content": "Theo Nghị định 100/2019..."},
        ]
        standalone = rewriter.rewrite(history, "nếu đi xe ô tô thì sao?")
        # => "mức phạt xe ô tô vượt đèn đỏ là bao nhiêu"
    """

    def __init__(self, llm: Optional[BaseChatModel] = None):
        self.llm = llm or create_chat_llm(temperature=0, max_tokens=256)

        self.chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", _REWRITE_SYSTEM_PROMPT),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{query}"),
                ]
            )
            | self.llm
            | StrOutputParser()
        )

    # -- helpers to convert dict history → LangChain messages --
    @staticmethod
    def _to_langchain_messages(
        chat_history: List[Dict[str, str]],
        max_assistant_chars: int = 200,
    ) -> List[HumanMessage | AIMessage]:
        """Convert ``[{"role": ..., "content": ...}]`` to LangChain messages.

        Assistant messages are truncated to ``max_assistant_chars`` to prevent
        the rewriter LLM from mimicking long answer styles instead of producing
        a short standalone query.
        """
        messages = []
        for msg in chat_history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            else:
                # Truncate long assistant responses — rewriter only needs the gist
                if len(content) > max_assistant_chars:
                    content = content[:max_assistant_chars] + "..."
                messages.append(AIMessage(content=content))
        return messages

    def rewrite(
        self,
        chat_history: List[Dict[str, str]],
        query: str,
    ) -> str:
        """Rewrite *query* into a standalone query given *chat_history*.

        If there is no history, the original query is returned immediately
        (no LLM call — saves latency and tokens).

        Args:
            chat_history: List of ``{"role": "user"|"assistant", "content": "..."}``
                dicts representing previous turns.
            query: The latest user query (potentially a follow-up).

        Returns:
            A self-contained query string suitable for the retrieval pipeline.
        """
        if not chat_history:
            return query

        messages = self._to_langchain_messages(chat_history)

        try:
            rewritten = self.chain.invoke(
                {
                    "chat_history": messages,
                    "query": query,
                }
            )
            rewritten = rewritten.strip()
            if (
                len(rewritten.splitlines()) != 1
                or len(rewritten) > max(240, len(query))
                or rewritten.startswith(("#", "- ", "```"))
            ):
                print("[rewrite] Expected a single search query. Using original query.")
                return query
            return rewritten
        except Exception as e:
            print(f"[!] Rewrite failed: {e}. Using original query.")
            return query
