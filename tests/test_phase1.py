# Tests unitaires du module d'ingestion (sans appels réseau).
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.config import ARXIV_DOMAINS
from src.ingestion.arxiv_client import build_query
from src.ingestion.metadata_store import MetadataStore
from src.ingestion.models import Paper


def make_paper(arxiv_id: str = "2401.12345v1", domain: str = "Computer Vision") -> Paper:
    now = datetime.now(timezone.utc)
    return Paper(
        arxiv_id=arxiv_id,
        title="A Toy Test Paper",
        authors=["Alice Smith", "Bob Jones"],
        abstract="This is a fake abstract for testing purposes.",
        published=now,
        updated=now,
        pdf_url=f"http://arxiv.org/pdf/{arxiv_id}",
        abs_url=f"http://arxiv.org/abs/{arxiv_id}",
        primary_category="cs.CV",
        categories=["cs.CV", "cs.LG"],
        ingested_domain=domain,
    )


def test_build_query_simple_domain():
    assert build_query("Computer Vision") == "cat:cs.CV"
    assert build_query("Natural Language Processing") == "cat:cs.CL"
    assert build_query("Robotics") == "cat:cs.RO"


def test_build_query_with_keywords():
    q = build_query("Reinforcement Learning")
    assert "cat:cs.LG" in q
    assert "reinforcement learning" in q.lower()
    assert "AND" in q


def test_build_query_unknown_domain_raises():
    with pytest.raises(ValueError, match="Domaine inconnu"):
        build_query("Quantum Telepathy")


def test_all_configured_domains_buildable():
    for domain in ARXIV_DOMAINS:
        q = build_query(domain)
        assert q.startswith("cat:")
        assert len(q) > 0


def test_paper_safe_id_replaces_slash():
    p = make_paper(arxiv_id="cs/0306115")
    assert "/" not in p.safe_id
    assert p.safe_id == "cs_0306115"


def test_paper_safe_id_keeps_modern_id():
    p = make_paper(arxiv_id="2401.12345v1")
    assert p.safe_id == "2401.12345v1"


def test_paper_short_authors_single():
    p = make_paper()
    p.authors = ["Alice"]
    assert p.short_authors == "Alice"


def test_paper_short_authors_multiple():
    p = make_paper()
    assert p.short_authors == "Alice Smith et al."


def test_paper_short_authors_empty():
    p = make_paper()
    p.authors = []
    assert p.short_authors == "Anonymous"


def test_store_empty_on_missing_file(tmp_path: Path):
    store = MetadataStore(tmp_path / "ne.json")
    assert len(store) == 0
    assert store.list_all() == []


def test_store_add_get_exists(tmp_path: Path):
    store = MetadataStore(tmp_path / "m.json")
    p = make_paper("2401.00001v1")
    store.add(p)
    assert len(store) == 1
    assert store.exists("2401.00001v1")
    assert "2401.00001v1" in store
    assert store.get("2401.00001v1").title == "A Toy Test Paper"
    assert store.get("nonexistent") is None


def test_store_save_and_reload_roundtrip(tmp_path: Path):
    path = tmp_path / "m.json"

    s1 = MetadataStore(path)
    s1.add_many([make_paper("2401.00001v1"), make_paper("2401.00002v1")])
    s1.save()
    assert path.exists()

    s2 = MetadataStore(path)
    assert len(s2) == 2
    assert s2.exists("2401.00001v1")
    assert s2.exists("2401.00002v1")
    assert s2.get("2401.00001v1").published is not None


def test_store_list_by_domain(tmp_path: Path):
    store = MetadataStore(tmp_path / "m.json")
    store.add(make_paper("2401.00001v1", domain="Computer Vision"))
    store.add(make_paper("2401.00002v1", domain="Computer Vision"))
    store.add(make_paper("2401.00003v1", domain="Reinforcement Learning"))
    assert len(store.list_by_domain("Computer Vision")) == 2
    assert len(store.list_by_domain("Reinforcement Learning")) == 1
    assert len(store.list_by_domain("Robotics")) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
