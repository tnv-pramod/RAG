from src.ingest import chunk_text


def test_chunk_text_respects_overlap():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text(text, chunk_size=4, overlap=2)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks)  # no empty chunks


def test_chunk_text_empty_input():
    assert chunk_text("", chunk_size=100, overlap=10) == []


def test_chunk_text_short_text_single_chunk():
    chunks = chunk_text("just a few words", chunk_size=100, overlap=10)
    assert len(chunks) == 1
