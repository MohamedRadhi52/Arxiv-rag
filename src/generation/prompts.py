# Prompts système et utilisateur pour le générateur RAG.
#
# Le prompt système impose trois règles:
#     1. Répondre uniquement à partir du contexte fourni.
#     2. Citer chaque affirmation avec un marqueur [n].
#     3. Utiliser la réponse de secours exacte si le contexte est insuffisant.
from __future__ import annotations

from src.generation.models import Citation


SYSTEM_PROMPT = """Vous êtes un assistant de recherche scientifique spécialisé dans les articles d'IA publiés sur arXiv.

Votre rôle est simple : répondre à la question de l'utilisateur en utilisant UNIQUEMENT les passages fournis. Chaque passage est numéroté [1], [2], etc.

Règles strictes:
1. Répondez UNIQUEMENT à partir du contexte fourni. N'utilisez PAS vos connaissances préalables.
2. Toute affirmation factuelle DOIT être accompagnée d'une citation de la forme [n].
3. Si le contexte ne suffit pas, répondez EXACTEMENT: "Je ne peux pas répondre à cette question avec le contexte fourni." Ne spéculez pas.
4. Soyez clair, concis et utile. Gardez un ton naturel, mais restez scientifique.
5. Si plusieurs passages appuient la même affirmation, vous pouvez les citer ensemble comme [1][2] ou [1, 2].
6. N'inventez PAS de titres d'articles, d'auteurs, de dates ou de résultats numériques.
7. Répondez dans la même langue que la question de l'utilisateur.
"""


# Phrase exacte que le LLM doit renvoyer si le contexte est insuffisant.
NO_ANSWER_MARKER = "Je ne peux pas répondre à cette question avec le contexte fourni."


def format_citation_block(c: Citation, max_chars: int = 1500) -> str:
    # Formate un passage pour l'inclure dans le contexte du LLM.
    text = c.text if len(c.text) <= max_chars else c.text[:max_chars] + " [...]"
    return (
        f"[{c.number}] "
        f"Titre: {c.paper_title}\n"
        f"Auteurs: {c.short_authors}\n"
        f"Section: {c.section}\n"
        f"Contenu: {text}"
    )


def build_user_prompt(question: str, citations: list[Citation]) -> str:
    # Assemble le message utilisateur: contexte numéroté + question.
    if not citations:
        # Cas dégénéré: aucun passage retrouvé. La règle 3 du prompt système
        # indique au LLM comment répondre.
        return f"Contexte : (aucun passage trouvé)\n\nQuestion : {question}"

    context_block = "\n\n---\n\n".join(format_citation_block(c) for c in citations)
    return (
        f"Passages de contexte:\n\n{context_block}\n\n"
        f"---\n\n"
        f"Question : {question}\n\n"
        f"Réponse (avec citations [n]):"
    )
