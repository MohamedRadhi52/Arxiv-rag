# Abstraction minimale pour les appels LLM.
#
# Le Protocol permet de tester le générateur avec un faux client et de remplacer
# le fournisseur concret sans toucher au reste du code.
from __future__ import annotations

import logging
from typing import Optional, Protocol

from src.config import settings

logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        ...


class MistralClient:
    # Client LLM concret basé sur le SDK officiel mistralai.

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        # La classe Mistral a changé d'emplacement selon les versions du SDK:
        #   - 1.x : `from mistralai import Mistral`
        #   - 2.x : `from mistralai.client import Mistral`
        # On tente les deux pour rester robuste.
        try:
            from mistralai import Mistral
        except ImportError:
            try:
                from mistralai.client import Mistral
            except ImportError as e:
                raise ImportError(
                    "Impossible d'importer 'Mistral' depuis le SDK mistralai. "
                    "Installez-le avec : pip install 'mistralai>=1.0,<2.0'"
                ) from e

        self.api_key = api_key or settings.mistral_api_key
        if not self.api_key:
            raise ValueError(
                "MISTRAL_API_KEY n'est pas définie. Ajoutez-la dans .env ou passez api_key="
            )
        self.model = model or settings.mistral_model
        self.client = Mistral(api_key=self.api_key)
        logger.info("MistralClient prêt (modèle=%s)", self.model)

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        response = self.client.chat.complete(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        # Selon la version du SDK, message.content peut être une chaîne ou une
        # liste de blocs typés. On gère les deux.
        msg = response.choices[0].message
        content = msg.content
        if isinstance(content, list):
            for block in content:
                txt = getattr(block, "text", None) or getattr(block, "content", None)
                if isinstance(txt, str):
                    return txt
            return ""
        return content or ""
