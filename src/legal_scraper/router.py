from typing import Literal
from tenacity import retry, stop_after_attempt, wait_exponential
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate

from legal_scraper.prompts import _ROUTER_SYSTEM_PROMPT, _ROUTER_USER_PROMPT
from legal_scraper.query_rewriter import create_chat_llm

IntentType = Literal["direct_answer", "retrieve", "reject", "cypher_query"]


class RouteIntent(BaseModel):
    intent: IntentType = Field(description="The classified intent of the user query.")


class QueryRouter:
    """Classifies user queries to determine the appropriate response strategy."""

    def __init__(self, llm=None):
        self.llm = llm or create_chat_llm(temperature=0, max_tokens=64)
        if hasattr(self.llm, "with_structured_output"):
            structured_llm = self.llm.with_structured_output(RouteIntent)
        else:
            # Fallback if the underlying LLM somehow doesn't support it, though most modern ones do
            structured_llm = self.llm

        self.chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", _ROUTER_SYSTEM_PROMPT),
                    ("human", "{query}"),
                ]
            )
            | structured_llm
        )

    def route(self, query: str) -> IntentType:
        """Classify the user query. Fallback to 'retrieve' on failure."""

        @retry(
            stop=stop_after_attempt(2),
            wait=wait_exponential(multiplier=1, min=2, max=5),
            reraise=True,
        )
        def _call():
            return self.chain.invoke({"query": _ROUTER_USER_PROMPT.format(query=query)})

        try:
            response = _call()
            if isinstance(response, RouteIntent):
                return response.intent
            return self._parse_intent_fallback(
                str(response.content if hasattr(response, "content") else response)
            )
        except Exception as e:
            print(f"Router error: {e}. Falling back to 'retrieve'.")
            return "retrieve"

    def _parse_intent_fallback(self, text: str) -> IntentType:
        """Simple fallback parsing using string matching if structured output wasn't used."""
        text = text.lower()
        if "direct_answer" in text:
            return "direct_answer"
        elif "reject" in text:
            return "reject"
        elif "cypher_query" in text:
            return "cypher_query"
        return "retrieve"
