"""Narrow provider port matching the extracted synchronous implementation."""
from typing import Protocol
from .providers import Requete, Reponse, ProviderIndisponible

class TextProvider(Protocol):
    def est_disponible(self) -> bool: ...
    def generer(self, requete: Requete) -> Reponse: ...

ProviderUnavailable = ProviderIndisponible
