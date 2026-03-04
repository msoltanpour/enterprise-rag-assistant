from datetime import datetime

from core.utils.metadata_store import ChunkMetadata, MetadataStore


def test_metadata_store_roundtrip(tmp_path):
    db_path = tmp_path / "meta.sqlite"
    store = MetadataStore(db_path=db_path)
    now = datetime.utcnow()
    item = ChunkMetadata(
        chunk_id="pdf:test:1:0",
        source_type="pdf",
        source_name="test.pdf",
        page=1,
        url=None,
        text_preview="hello world",
        created_at=now,
    )
    store.upsert_chunks([item])

    fetched = store.get_metadata_batch(["pdf:test:1:0"])
    assert "pdf:test:1:0" in fetched
    m = fetched["pdf:test:1:0"]
    assert m.source_name == "test.pdf"
    assert m.page == 1

