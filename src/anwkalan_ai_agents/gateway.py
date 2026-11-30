"""Provider selection through injected configuration; no ORM or billing."""
from .providers import BaseProvider, ProviderIndisponible, Requete, Reponse, adaptateur_pour
from .config import load_provider

class ProviderGateway:
    def __init__(self, provider: BaseProvider):
        self.provider = provider

    @classmethod
    def from_environment(cls):
        pair = load_provider()
        if pair is None:
            raise ProviderIndisponible("No provider configured")
        return cls(adaptateur_pour(*pair))

    def available(self) -> bool:
        return self.provider.est_disponible()

    def generate(self, request: Requete) -> Reponse:
        if not self.available():
            raise ProviderIndisponible("Configured provider unavailable")
        # Do not automatically retry a possibly billed or ambiguous request.
        # The private caller owns authorisation, idempotency and metering.
        return self.provider.generer(request)
