# Configuration globale du projet chargée depuis .env via pydantic-settings.
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mistral_api_key: str = ""
    mistral_model: str = "mistral-small-latest"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    chroma_persist_dir: str = "./data/chroma_db"
    pdf_cache_dir: str = "./data/raw_pdfs"

    top_k_semantic: int = 20
    top_k_bm25: int = 20
    top_k_reranked: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 100

    default_num_papers: int = 20

    @property
    def chroma_dir(self) -> Path:
        path = PROJECT_ROOT / self.chroma_persist_dir.lstrip("./")
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def pdf_dir(self) -> Path:
        path = PROJECT_ROOT / self.pdf_cache_dir.lstrip("./")
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()


# Correspondance entre un domaine lisible et une catégorie arXiv, avec une
# liste optionnelle de mots-clés. Les mots-clés sont utiles pour les catégories
# larges comme cs.LG quand on veut cibler un sous-domaine (par ex. RL).
ARXIV_DOMAINS: dict[str, dict] = {
    "Computer Vision":             {"category": "cs.CV", "keywords": None},
    "Natural Language Processing": {"category": "cs.CL", "keywords": None},
    "Reinforcement Learning":      {"category": "cs.LG", "keywords": ["reinforcement learning"]},
    "Machine Learning":            {"category": "cs.LG", "keywords": None},
    "Artificial Intelligence":     {"category": "cs.AI", "keywords": None},
    "Robotics":                    {"category": "cs.RO", "keywords": None},
    "Information Retrieval":       {"category": "cs.IR", "keywords": None},
}


if __name__ == "__main__":
    print("Configuration chargée")
    print(f"  Modèle Mistral       : {settings.mistral_model}")
    print(f"  Modèle d'embedding   : {settings.embedding_model}")
    print(f"  Modèle de reranking  : {settings.reranker_model}")
    print(f"  Dossier Chroma       : {settings.chroma_dir}")
    print(f"  Dossier PDF          : {settings.pdf_dir}")
    print(f"  Clé API configurée   : {bool(settings.mistral_api_key)}")
    print(f"  Domaines             : {list(ARXIV_DOMAINS.keys())}")
