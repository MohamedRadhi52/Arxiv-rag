# Tests unitaires du parsing, de la détection de sections et du découpage.
#
# Aucun vrai PDF n'est utilisé ici : les tests travaillent sur des chaînes
# brutes pour isoler la logique de détection et de découpage.
from datetime import datetime, timezone

import pytest

from src.indexing.chunker import chunk_paper
from src.indexing.pdf_parser import clean_text
from src.indexing.section_detector import (
    detect_sections,
    normalize_section_header,
)
from src.ingestion.models import Paper


def make_paper() -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id="2401.99999v1",
        title="Toy Paper for Tests",
        authors=["Alice", "Bob"],
        abstract="Test abstract.",
        published=now,
        updated=now,
        pdf_url="http://arxiv.org/pdf/2401.99999v1",
        abs_url="http://arxiv.org/abs/2401.99999v1",
        primary_category="cs.CV",
        categories=["cs.CV"],
        ingested_domain="Computer Vision",
    )


def test_clean_text_replaces_ligatures():
    assert clean_text("e\ufb03cient \ufb01le") == "efficient file"


def test_clean_text_fixes_hyphenation():
    assert clean_text("inter-\nesting word") == "interesting word"


def test_clean_text_collapses_whitespace():
    assert clean_text("hello    world\t\tfoo") == "hello world foo"


def test_clean_text_preserves_paragraph_breaks():
    out = clean_text("First para.\n\nSecond para.")
    assert "\n\n" in out


def test_clean_text_collapses_excessive_newlines():
    out = clean_text("a\n\n\n\n\nb")
    assert "\n\n\n" not in out


def test_recognizes_canonical_headers():
    assert normalize_section_header("Abstract") == "Abstract"
    assert normalize_section_header("Introduction") == "Introduction"
    assert normalize_section_header("Method") == "Method"
    assert normalize_section_header("Conclusion") == "Conclusion"


def test_recognizes_uppercase_headers():
    assert normalize_section_header("ABSTRACT") == "Abstract"
    assert normalize_section_header("INTRODUCTION") == "Introduction"


def test_recognizes_numbered_headers():
    assert normalize_section_header("1. Introduction") == "Introduction"
    assert normalize_section_header("3 Method") == "Method"
    assert normalize_section_header("4.1 Experiments") == "Experiments"
    assert normalize_section_header("II. Background") == "Background"


def test_recognizes_synonyms():
    assert normalize_section_header("Methods") == "Method"
    assert normalize_section_header("Methodology") == "Method"
    assert normalize_section_header("Approach") == "Method"
    assert normalize_section_header("Related Work") == "Related Work"
    assert normalize_section_header("Prior Work") == "Related Work"
    assert normalize_section_header("Experimental Results") == "Results"


def test_handles_trailing_punctuation():
    assert normalize_section_header("Introduction:") == "Introduction"
    assert normalize_section_header("Method.") == "Method"


def test_rejects_non_headers():
    assert normalize_section_header("This is a regular sentence about methods.") is None
    assert normalize_section_header("") is None
    assert normalize_section_header("x" * 100) is None


def test_detect_sections_basic_paper():
    text = """A Toy Paper Title
Alice and Bob

Abstract
We propose a toy method.

1. Introduction
This is the introduction.
It has multiple lines.

2. Method
We use deep learning.

3. Experiments
We test on MNIST.

4. Conclusion
We did it.

References
[1] Foo et al.
"""
    sections = detect_sections(text)
    names = [s[0] for s in sections]
    assert "Header" in names
    assert "Abstract" in names
    assert "Introduction" in names
    assert "Method" in names
    assert "Experiments" in names
    assert "Conclusion" in names
    assert "References" not in names


def test_detect_sections_no_headers_falls_back():
    text = "Lorem ipsum dolor sit amet, consectetur adipiscing elit."
    sections = detect_sections(text)
    assert sections == [("Body", text)]


def test_detect_sections_empty_text():
    assert detect_sections("") == []


def test_detect_sections_content_assignment():
    text = """Abstract
This is the abstract content.

1. Introduction
This is the intro content.
"""
    sections = detect_sections(text)
    sec_dict = dict(sections)
    assert "abstract content" in sec_dict["Abstract"]
    assert "intro content" in sec_dict["Introduction"]
    assert "intro content" not in sec_dict["Abstract"]


def test_chunk_paper_basic():
    paper = make_paper()
    sections = [
        ("Abstract", "We propose a method. " * 50),
        ("Method", "Our method uses neural networks. " * 80),
    ]
    chunks = chunk_paper(paper, sections, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1
    indices = [c.chunk_index for c in chunks]
    assert indices == sorted(indices)
    abstract_chunks = [c for c in chunks if c.section == "Abstract"]
    method_chunks = [c for c in chunks if c.section == "Method"]
    assert len(abstract_chunks) >= 1
    assert len(method_chunks) >= 1


def test_chunk_paper_metadata_propagation():
    paper = make_paper()
    sections = [("Abstract", "Some text here. " * 30)]
    chunks = chunk_paper(paper, sections, chunk_size=300, chunk_overlap=50)
    c = chunks[0]
    assert c.arxiv_id == paper.arxiv_id
    assert c.paper_title == paper.title
    assert c.paper_authors == paper.authors
    assert c.paper_pdf_url == paper.pdf_url
    assert c.paper_primary_category == paper.primary_category


def test_chunk_paper_skips_short_pieces():
    paper = make_paper()
    sections = [("Abstract", "tiny.")]
    chunks = chunk_paper(paper, sections)
    assert len(chunks) == 0


def test_chunk_paper_unique_chunk_ids():
    paper = make_paper()
    sections = [
        ("Abstract", "Lorem ipsum dolor sit amet. " * 50),
        ("Method", "Method content here. " * 50),
        ("Results", "Results description. " * 50),
    ]
    chunks = chunk_paper(paper, sections, chunk_size=300, chunk_overlap=50)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert c.chunk_id.startswith(paper.safe_id + "_")


def test_chunk_to_chroma_metadata_is_flat():
    # Les métadonnées Chroma n'acceptent que des valeurs scalaires.
    paper = make_paper()
    sections = [("Abstract", "Some content. " * 30)]
    chunks = chunk_paper(paper, sections, chunk_size=300, chunk_overlap=50)
    meta = chunks[0].to_chroma_metadata()
    for k, v in meta.items():
        assert isinstance(v, (str, int, float, bool)), f"{k}={v!r} is not a scalar"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
