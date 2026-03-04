from core.ingestion.chunking import simple_char_chunk


def test_simple_char_chunk_basic():
    text = "a" * 1000
    chunks = simple_char_chunk(
        text=text,
        source_type="pdf",
        source_name="test.pdf",
        page=1,
    )
    assert len(chunks) >= 1
    for c in chunks:
        assert c.text
        assert c.source_type == "pdf"
        assert c.source_name == "test.pdf"
        assert c.page == 1

