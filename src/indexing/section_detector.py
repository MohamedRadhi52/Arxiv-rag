# Détection des sections dans les articles scientifiques.
#
# Chaque ligne est comparée à une liste d'en-têtes canoniques. Une ligne reconnue
# ouvre une nouvelle section, dont le contenu s'arrête au prochain en-tête.
import logging
import re

logger = logging.getLogger(__name__)

# Correspondance entre un en-tête normalisé et le nom canonique de section.
SECTION_KEYWORDS: dict[str, str] = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "intro": "Introduction",
    "background": "Background",
    "preliminaries": "Background",
    "related work": "Related Work",
    "prior work": "Related Work",
    "literature review": "Related Work",
    "method": "Method",
    "methods": "Method",
    "methodology": "Method",
    "approach": "Method",
    "proposed method": "Method",
    "proposed approach": "Method",
    "model": "Method",
    "architecture": "Method",
    "framework": "Method",
    "experiment": "Experiments",
    "experiments": "Experiments",
    "experimental setup": "Experiments",
    "setup": "Experiments",
    "implementation": "Experiments",
    "implementation details": "Experiments",
    "result": "Results",
    "results": "Results",
    "evaluation": "Results",
    "experimental results": "Results",
    "empirical evaluation": "Results",
    "discussion": "Discussion",
    "analysis": "Discussion",
    "ablation": "Discussion",
    "ablation study": "Discussion",
    "ablation studies": "Discussion",
    "limitations": "Discussion",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "future work": "Conclusion",
    "summary": "Conclusion",
    "concluding remarks": "Conclusion",
    "references": "References",
    "bibliography": "References",
    "acknowledgments": "Acknowledgments",
    "acknowledgements": "Acknowledgments",
    "appendix": "Appendix",
    "appendices": "Appendix",
}

MAX_HEADER_LEN = 80


def normalize_section_header(line: str) -> str | None:
    # Renvoie le nom canonique si `line` ressemble à un en-tête, sinon None.
    #
    #     Tolère la numérotation ('1.', '1.1', 'I.', '(1)') et la ponctuation finale.
    #
    line = line.strip()
    if not line or len(line) > MAX_HEADER_LEN:
        return None

    line = line.rstrip(".:;")

    line = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", line)
    line = re.sub(r"^[IVX]+\.\s+", "", line)
    line = re.sub(r"^\(\d+\)\s+", "", line)

    return SECTION_KEYWORDS.get(line.lower().strip())


def detect_sections(text: str) -> list[tuple[str, str]]:
    # Découpe `text` en tuples (nom_de_section, contenu).
    #
    #     Comportement:
    #     - le texte avant le premier en-tête est étiqueté 'Header';
    #     - si aucun en-tête n'est trouvé, tout le texte devient 'Body';
    #     - 'References' et 'Acknowledgments' sont ignorés car peu utiles au QA.
    #
    if not text.strip():
        return []

    lines = text.split("\n")

    headers: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        canonical = normalize_section_header(line)
        if canonical:
            headers.append((i, canonical))

    if not headers:
        logger.debug("Aucune section détectée, tout le texte est renvoyé comme 'Body'")
        return [("Body", text.strip())]

    sections: list[tuple[str, str]] = []

    if headers[0][0] > 0:
        prefix = "\n".join(lines[: headers[0][0]]).strip()
        if prefix:
            sections.append(("Header", prefix))

    for idx, (line_i, name) in enumerate(headers):
        next_i = headers[idx + 1][0] if idx + 1 < len(headers) else len(lines)
        content = "\n".join(lines[line_i + 1 : next_i]).strip()
        if content:
            sections.append((name, content))

    sections = [(name, content) for name, content in sections
                if name not in {"References", "Acknowledgments"}]

    logger.info("%d sections détectées : %s", len(sections), [s[0] for s in sections])
    return sections
