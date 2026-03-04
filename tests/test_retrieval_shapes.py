from sentence_transformers import SentenceTransformer

from core.retrieval.vector_store import build_vector_store


def test_retrieval_returns_expected_shape(tmp_path, monkeypatch):
    # Use one of the configured open-source embedding models
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    store = build_vector_store("test_knowledge", embedding_model=model)
    ids = ["id1", "id2"]
    texts = ["hello world", "another document"]
    store.add_texts(ids, texts)

    res = store.search("hello", top_k=2)
    assert isinstance(res, list)
    assert all(len(t) == 2 for t in res)

