from scripts.verify_db import validation_errors


def ready_status():
    return {
        "documents": 2,
        "retrieval_nodes": 6,
        "embedding_counts": {
            "Article": {"total": 2, "embedded": 2},
            "Clause": {"total": 2, "embedded": 2},
            "Point": {"total": 2, "embedded": 2},
        },
        "missing_indexes": [],
        "offline_indexes": [],
    }


def test_validation_errors_accepts_ready_database():
    assert validation_errors(ready_status()) == []


def test_validation_errors_rejects_missing_index_and_embeddings():
    status = ready_status()
    status["embedding_counts"]["Point"]["embedded"] = 1
    status["missing_indexes"] = ["Point_embedding_index"]

    errors = validation_errors(status)

    assert any("Point embeddings are incomplete" in error for error in errors)
    assert any("Point_embedding_index" in error for error in errors)
