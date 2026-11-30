"""Les adaptateurs de fournisseurs, derriere une interface unique.

Regle : **aucun appel direct a un fournisseur ailleurs dans le projet.**
Pas de `openai.chat(...)` disperse. Tout passe par `LLMGateway`, pour que
changer de fournisseur ne fasse pas reecrire N'kalan.

Les cles d'API viennent des variables d'environnement, jamais de la base ni
de l'interface d'administration.
"""

import json
import time
import urllib.error
import urllib.request
import uuid
from base64 import b64encode
from dataclasses import dataclass, field


@dataclass
class Requete:
    """Ce qu'on demande au modele, sans rien savoir du fournisseur."""

    instructions: str
    message: str
    historique: list = field(default_factory=list)
    images: list = field(default_factory=list)
    temperature: float = 0.2
    max_tokens: int = 800


@dataclass
class Reponse:
    """Ce que le modele renvoie, plus de quoi facturer et diagnostiquer."""

    texte: str
    fournisseur: str
    modele: str
    input_tokens: int = 0
    output_tokens: int = 0
    latence_ms: int = 0
    usage_verified: bool = False
    llm_used: bool = True


# Sans agent utilisateur, `urllib` s'annonce « Python-urllib » — une
# signature que Cloudflare bloque d'office avec une erreur 1010, avant meme
# que le fournisseur voie la requete. Le symptome est un 403 qui ressemble
# a une cle invalide et n'en est pas une. Groq est derriere Cloudflare ;
# d'autres le seront demain.
AGENT_UTILISATEUR = "AnwKalan/1.0 (+https://anwkalan.com)"


class ProviderIndisponible(Exception):
    """Le fournisseur n'est pas configure ou ne repond pas."""


def token_usage(usage, input_field, output_field, extra_output=None):
    if not isinstance(usage,dict): return 0,0,False
    i=usage.get(input_field); o=usage.get(output_field)
    extra=usage.get(extra_output,0) if extra_output else 0
    valid=all(type(v) is int and v>=0 for v in (i,o,extra))
    return (i,o+extra,True) if valid else (0,0,False)


class BaseProvider:
    nom = "base"

    def __init__(self, configuration=None, modele=None):
        # `configuration` est un AIProvider, `modele` un AIModel : les
        # adaptateurs ne lisent jamais les reglages du projet directement.
        self.configuration = configuration
        self.modele = modele
        if configuration is not None:
            self.nom = configuration.name

    @property
    def identifiant_modele(self):
        return getattr(self.modele, "identifier", "") or "inconnu"

    def est_disponible(self) -> bool:
        raise NotImplementedError

    def generer(self, requete: Requete) -> Reponse:
        raise NotImplementedError

    def transcrire(self, audio: bytes, mime_type: str, filename: str, attendu: str = "") -> Reponse:
        raise ProviderIndisponible(
            f"{self.nom} ne fournit pas de transcription audio compatible."
        )

    def tester(self):
        """Verifie la configuration sans facturer une vraie generation."""
        if not self.est_disponible():
            raise ProviderIndisponible("Fournisseur non configuré.")
        return True


class PedagogicalStubProvider(BaseProvider):
    """Repli sans aucun appel reseau.

    Il ne « comprend » rien : il renvoie une relance pedagogique construite a
    partir du contexte scolaire. Il fait tourner et tester toute la chaine
    N'kalan tant qu'aucun vrai modele n'est branche — et il reste le filet
    quand le fournisseur configure tombe.

    Il ne donne jamais la reponse : c'est la regle du moteur, pas une
    limitation technique.
    """

    nom = "stub"

    def est_disponible(self) -> bool:
        return True

    def generer(self, requete: Requete) -> Reponse:
        marqueur = "[CONTENU_DU_COURS]"
        if marqueur in requete.instructions:
            contenu = requete.instructions.split(marqueur, 1)[1]
            contenu = contenu.partition("\n[FIN_CONTENU_DU_COURS]")[0].strip()
            texte = (
                "Voici l'essentiel de ton cours :\n\n"
                f"{contenu}\n\n"
                "Dis-moi quelle phrase ou quelle étape tu veux que je reprenne "
                "plus lentement avec un autre exemple."
            )
        else:
            texte = (
                "Je n'ai pas encore de modèle branché, mais je sais où tu en es. "
                "Reprends l'énoncé et dis-moi la première étape que tu vois : "
                "on avance ensemble à partir de là."
            )
        return Reponse(
            texte=texte,
            fournisseur=self.nom,
            modele="stub-pedagogique",
            llm_used=False,
        )


class OpenAICompatibleProvider(BaseProvider):
    """OpenAI et tout service qui parle son protocole.

    Un seul adaptateur couvre OpenAI, Groq, DeepSeek, Mistral, OpenRouter,
    Ollama, LM Studio, vLLM… : il suffit de changer l'adresse de base en
    base de donnees. C'est ce qui rend le fournisseur reellement optionnel.
    """

    nom = "openai_compatible"
    url_par_defaut = "https://api.openai.com/v1"

    @property
    def adresse(self):
        base = (getattr(self.configuration, "base_url", "") or self.url_par_defaut).rstrip("/")
        return f"{base}/chat/completions"

    def est_disponible(self) -> bool:
        return bool(getattr(self.configuration, "cle", ""))

    def _charge_utile(self, requete: Requete):
        messages = [{"role": "system", "content": requete.instructions}]
        for item in requete.historique:
            role = "assistant" if item.get("role") == "nkalan" else item.get("role")
            if role in ("user", "student"):
                role = "user"
            if role in ("system", "user", "assistant"):
                messages.append({"role": role, "content": item.get("content", "")})
        contenu = [{"type": "text", "text": requete.message}]
        for image in requete.images:
            encoded = b64encode(image["data"]).decode("ascii")
            contenu.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image['mime_type']};base64,{encoded}"
                    },
                }
            )
        messages.append(
            {"role": "user", "content": contenu if requete.images else requete.message}
        )
        charge = {
            "model": self.identifiant_modele,
            "messages": messages,
            "temperature": requete.temperature,
            "max_tokens": requete.max_tokens,
        }
        # DeepSeek V4 utilise le même identifiant de modèle dans les deux
        # modes. La capacité déclarée dans Platform décide donc si N'kalan
        # demande une réponse rapide ou un raisonnement approfondi.
        base = (getattr(self.configuration, "base_url", "") or "").lower()
        if "api.deepseek.com" in base and (
            self.identifiant_modele.startswith("deepseek-v4-")
            or self.identifiant_modele.startswith("deepseek-")
        ):
            est_transcription = requete.temperature == 0.0 and bool(requete.images)
            raisonnement = (
                not est_transcription
                and bool(self.modele and self.modele.sait("reasoning"))
            )
            charge["thinking"] = {
                "type": "enabled" if raisonnement else "disabled"
            }
            if raisonnement:
                charge["reasoning_effort"] = "high"
            else:
                charge.pop("temperature", None)
        return charge

    def generer(self, requete: Requete) -> Reponse:
        if not self.est_disponible():
            raise ProviderIndisponible(
                f"Aucune clé dans {self.configuration.api_key_env or 'l’environnement'}."
            )

        corps = json.dumps(self._charge_utile(requete)).encode("utf-8")
        demande = urllib.request.Request(
            self.adresse,
            data=corps,
            headers={
                "User-Agent": AGENT_UTILISATEUR,
                "Authorization": f"Bearer {self.configuration.cle}",
                "Content-Type": "application/json",
            },
        )

        depart = time.monotonic()
        try:
            with urllib.request.urlopen(demande, timeout=30) as reponse:
                donnees = json.loads(reponse.read().decode("utf-8"))
        except urllib.error.HTTPError as erreur:
            detail = erreur.read().decode("utf-8", errors="replace")[:300]
            raise ProviderIndisponible(f"{erreur.code} — {detail}") from erreur
        except (urllib.error.URLError, TimeoutError) as erreur:
            raise ProviderIndisponible(f"Injoignable : {erreur}") from erreur

        input_tokens,output_tokens,verified=token_usage(donnees.get('usage'),'prompt_tokens','completion_tokens')
        return Reponse(
            texte=donnees["choices"][0]["message"]["content"],
            fournisseur=self.nom,
            modele=self.identifiant_modele,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_verified=verified,
            latence_ms=int((time.monotonic() - depart) * 1000),
        )

    def transcrire(self, audio: bytes, mime_type: str, filename: str, attendu: str = "") -> Reponse:
        if not self.est_disponible():
            raise ProviderIndisponible("Fournisseur audio non configuré.")
        base = (getattr(self.configuration, "base_url", "") or self.url_par_defaut).rstrip("/")
        boundary = f"----anwkalan-{uuid.uuid4().hex}"
        parties = []

        def champ(nom, valeur):
            parties.extend(
                [
                    f"--{boundary}\r\n".encode(),
                    f'Content-Disposition: form-data; name="{nom}"\r\n\r\n'.encode(),
                    str(valeur).encode(),
                    b"\r\n",
                ]
            )

        champ("model", self.identifiant_modele)
        champ("language", "fr")
        # Quand on sait ce que l'enfant devait lire, on le dit au moteur.
        # Whisper s'en sert comme amorce : sur une voix jeune, hesitante et
        # enregistree au telephone, cela fait la difference entre « Ali va a
        # l'ecole » et une bouillie de syllabes. Ce n'est pas de la triche —
        # le moteur reste libre de transcrire autre chose, et c'est
        # precisement ce qui permet de detecter l'erreur de lecture.
        if attendu:
            champ("prompt", attendu[:400])
        parties.extend(
            [
                f"--{boundary}\r\n".encode(),
                (
                    f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                    f"Content-Type: {mime_type}\r\n\r\n"
                ).encode(),
                audio,
                b"\r\n",
                f"--{boundary}--\r\n".encode(),
            ]
        )
        demande = urllib.request.Request(
            f"{base}/audio/transcriptions",
            data=b"".join(parties),
            headers={
                "User-Agent": AGENT_UTILISATEUR,
                "Authorization": f"Bearer {self.configuration.cle}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        depart = time.monotonic()
        try:
            with urllib.request.urlopen(demande, timeout=60) as reponse:
                donnees = json.loads(reponse.read().decode("utf-8"))
        except urllib.error.HTTPError as erreur:
            detail = erreur.read().decode("utf-8", errors="replace")[:300]
            raise ProviderIndisponible(f"{erreur.code} — {detail}") from erreur
        except (urllib.error.URLError, TimeoutError) as erreur:
            raise ProviderIndisponible(f"Injoignable : {erreur}") from erreur
        return Reponse(
            texte=donnees.get("text", "").strip(),
            fournisseur=self.nom,
            modele=self.identifiant_modele,
            latence_ms=int((time.monotonic() - depart) * 1000),
        )


class OpenAIProvider(OpenAICompatibleProvider):
    """OpenAI : le protocole compatible, avec son adresse par defaut."""

    nom = "openai"


class GeminiProvider(BaseProvider):
    """Google Gemini, dont le protocole differe."""

    nom = "gemini"
    url_par_defaut = "https://generativelanguage.googleapis.com/v1beta"

    def est_disponible(self) -> bool:
        return bool(getattr(self.configuration, "cle", ""))

    def generer(self, requete: Requete) -> Reponse:
        if not self.est_disponible():
            raise ProviderIndisponible(
                f"Aucune clé dans {self.configuration.api_key_env or 'l’environnement'}."
            )

        base = (self.configuration.base_url or self.url_par_defaut).rstrip("/")
        adresse = (
            f"{base}/models/{self.identifiant_modele}:generateContent"
            f"?key={self.configuration.cle}"
        )
        parts = [{"text": requete.message}]
        for image in requete.images:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": image["mime_type"],
                        "data": b64encode(image["data"]).decode("ascii"),
                    }
                }
            )
        corps = json.dumps(
            {
                "system_instruction": {"parts": [{"text": requete.instructions}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": requete.temperature,
                    "maxOutputTokens": requete.max_tokens,
                },
            }
        ).encode("utf-8")

        depart = time.monotonic()
        try:
            demande = urllib.request.Request(
                adresse,
                data=corps,
                headers={
                    "User-Agent": AGENT_UTILISATEUR,
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(demande, timeout=30) as reponse:
                donnees = json.loads(reponse.read().decode("utf-8"))
        except urllib.error.HTTPError as erreur:
            detail = erreur.read().decode("utf-8", errors="replace")[:300]
            raise ProviderIndisponible(f"{erreur.code} — {detail}") from erreur
        except (urllib.error.URLError, TimeoutError) as erreur:
            raise ProviderIndisponible(f"Injoignable : {erreur}") from erreur

        input_tokens,output_tokens,verified=token_usage(donnees.get('usageMetadata'),'promptTokenCount','candidatesTokenCount','thoughtsTokenCount')
        return Reponse(
            texte=donnees["candidates"][0]["content"]["parts"][0]["text"],
            fournisseur=self.nom,
            modele=self.identifiant_modele,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_verified=verified,
            latence_ms=int((time.monotonic() - depart) * 1000),
        )

    def transcrire(self, audio: bytes, mime_type: str, filename: str, attendu: str = "") -> Reponse:
        requete = Requete(
            instructions="Transcris fidèlement cet audio en français. Réponds uniquement avec la transcription.",
            message="Transcris cet enregistrement.",
            images=[{"data": audio, "mime_type": mime_type}],
            temperature=0,
        )
        return self.generer(requete)


class AnthropicProvider(BaseProvider):
    nom = "anthropic"
    url_par_defaut = "https://api.anthropic.com/v1"

    def est_disponible(self) -> bool:
        return bool(getattr(self.configuration, "cle", ""))

    def generer(self, requete: Requete) -> Reponse:
        if not self.est_disponible():
            raise ProviderIndisponible(
                f"Aucune clé dans {self.configuration.api_key_env or 'l’environnement'}."
            )

        base = (self.configuration.base_url or self.url_par_defaut).rstrip("/")
        contenu = [{"type": "text", "text": requete.message}]
        for image in requete.images:
            contenu.insert(
                0,
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": image["mime_type"],
                        "data": b64encode(image["data"]).decode("ascii"),
                    },
                },
            )
        corps = json.dumps(
            {
                "model": self.identifiant_modele,
                "system": requete.instructions,
                "messages": [{"role": "user", "content": contenu}],
                "max_tokens": requete.max_tokens,
                "temperature": requete.temperature,
            }
        ).encode("utf-8")

        depart = time.monotonic()
        try:
            demande = urllib.request.Request(
                f"{base}/messages",
                data=corps,
                headers={
                    "User-Agent": AGENT_UTILISATEUR,
                    "x-api-key": self.configuration.cle,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(demande, timeout=30) as reponse:
                donnees = json.loads(reponse.read().decode("utf-8"))
        except urllib.error.HTTPError as erreur:
            detail = erreur.read().decode("utf-8", errors="replace")[:300]
            raise ProviderIndisponible(f"{erreur.code} — {detail}") from erreur
        except (urllib.error.URLError, TimeoutError) as erreur:
            raise ProviderIndisponible(f"Injoignable : {erreur}") from erreur

        input_tokens,output_tokens,verified=token_usage(donnees.get('usage'),'input_tokens','output_tokens')
        return Reponse(
            texte=donnees["content"][0]["text"],
            fournisseur=self.nom,
            modele=self.identifiant_modele,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_verified=verified,
            latence_ms=int((time.monotonic() - depart) * 1000),
        )


# Le registre : ajouter un type de fournisseur, c'est ajouter une ligne ici.
# Ajouter un fournisseur, en revanche, ne demande aucune ligne de code.
ADAPTATEURS = {
    "openai": OpenAIProvider,
    "openai_compatible": OpenAICompatibleProvider,
    "gemini": GeminiProvider,
    "anthropic": AnthropicProvider,
    "stub": PedagogicalStubProvider,
}


def adaptateur_pour(configuration, modele=None):
    """Fabrique l'adaptateur decrit par la configuration en base."""
    classe = ADAPTATEURS.get(configuration.provider_type)
    if classe is None:
        raise ProviderIndisponible(
            f"Type de fournisseur inconnu : {configuration.provider_type}."
        )
    return classe(configuration=configuration, modele=modele)
