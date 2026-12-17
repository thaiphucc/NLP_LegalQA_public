from langchain_core.language_models.fake_chat_models import FakeListChatModel

from legal_scraper.query_rewriter import QueryRewriter


def test_answer_shaped_rewrite_keeps_original_search_query():
    model = FakeListChatModel(
        responses=["Under the previous decree:\n\n## Cars\n\n- Fine: 4 to 6 million."]
    )
    rewriter = QueryRewriter(llm=model)

    query = "What is the fine for running a red light?"
    history = [{"role": "user", "content": "Which rules apply to traffic offences?"}]

    assert rewriter.rewrite(history, query) == query


def test_follow_up_accepts_a_single_standalone_query():
    standalone = "What is the fine for running a red light in a car?"
    rewriter = QueryRewriter(llm=FakeListChatModel(responses=[standalone]))

    history = [{"role": "user", "content": "What if a motorcycle runs a red light?"}]

    assert rewriter.rewrite(history, "What about a car?") == standalone
