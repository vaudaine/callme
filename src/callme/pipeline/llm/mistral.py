from typing import AsyncGenerator

from llama_cpp import Llama

from .base import BaseLLM


class MistralLLM(BaseLLM):
    """
    Implémentation LLM basée sur Mistral 7B via llama-cpp-python.
    Installe avec : pip install llama-cpp-python
    Modèle : https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3
    (prendre la version .gguf Q4_K_M)
    """

    def __init__(
        self,
        model_path: str,
        system_prompt: str,
        n_gpu_layers: int = -1,
        n_ctx: int = 2048,
        max_tokens: int = 150,
        temperature: float = 0.7,
        max_history_turns: int = 6
    ):
        self.model_path = model_path
        self.system_prompt = system_prompt
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self.max_tokens = max_tokens
        self.temperature = temperature
        # Nombre de tours récents conservés dans le prompt (anti-débordement de
        # contexte). La mémoire longue est assurée par le RAG, pas par l'historique.
        self.max_history_turns = max_history_turns
        self.model = None

        # Historique pour garder le contexte de la conversation
        self.history = []

        # Contexte mémoire injecté pour l'appel en cours (souvenirs RAG)
        self.call_context = ""

    def load(self) -> None:
        print(f"[LLM] Chargement Mistral 7B depuis {self.model_path}...")
        self.model = Llama(
            model_path=self.model_path,
            n_gpu_layers=self.n_gpu_layers,
            n_ctx=self.n_ctx,
            verbose=False
        )
        print("[LLM] Modèle chargé ✅")

    def unload(self) -> None:
        self.model = None
        print("[LLM] Modèle déchargé")

    def reset_conversation(self, extra_context: str = "") -> None:
        """Réinitialise la conversation (ex: nouvel appel).

        extra_context : souvenirs de l'appelant à injecter dans le prompt système.
        """
        self.history = []
        self.call_context = extra_context
        print("[LLM] Conversation réinitialisée")

    def _build_prompt(self, user_text: str) -> str:
        """
        Construit le prompt au format Mistral Instruct.
        Format : <s>[INST] <<SYS>>system<</SYS>> user [/INST] assistant </s>
        """
        system_block = self.system_prompt
        if self.call_context:
            system_block += f"\n\n{self.call_context}"
        prompt = f"<s>[INST] <<SYS>>\n{system_block}\n<</SYS>>\n\n"

        # On ne garde que les derniers tours pour ne pas déborder de n_ctx.
        recent = self.history[-self.max_history_turns :] if self.max_history_turns else self.history

        # Ajoute l'historique de conversation (tronqué)
        for i, (user, assistant) in enumerate(recent):
            if i == 0:
                prompt += f"{user} [/INST] {assistant} </s>"
            else:
                prompt += f"<s>[INST] {user} [/INST] {assistant} </s>"

        # Message actuel
        if recent:
            prompt += f"<s>[INST] {user_text} [/INST]"
        else:
            prompt += f"{user_text} [/INST]"

        return prompt

    def complete(self, prompt: str) -> str:
        """Génération one-shot indépendante de la conversation (résumés, etc.).

        N'utilise NI le system prompt de l'assistant, NI l'historique, NI le
        contexte mémoire : c'est une complétion isolée, pour des tâches annexes
        comme la mise à jour de la fiche appelant.
        """
        if self.model is None:
            raise RuntimeError("Modèle non chargé. Appelle load() d'abord.")
        full = f"<s>[INST] {prompt} [/INST]"
        output = self.model(
            full,
            max_tokens=self.max_tokens,
            temperature=0.3,
            stop=["</s>", "[INST]"],
        )
        return output["choices"][0]["text"].strip()

    async def generate(self, user_text: str) -> str:
        """Génère une réponse complète."""
        if self.model is None:
            raise RuntimeError("Modèle non chargé. Appelle load() d'abord.")
        prompt = self._build_prompt(user_text)

        output = self.model(
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=["</s>", "[INST]"]
        )

        response = output["choices"][0]["text"].strip()

        # Mémorise l'échange
        self.history.append((user_text, response))

        return response

    async def generate_stream(self, user_text: str) -> AsyncGenerator[str, None]:
        """Génère token par token pour démarrer le TTS au plus tôt."""
        if self.model is None:
            raise RuntimeError("Modèle non chargé.")

        prompt = self._build_prompt(user_text)
        full_response = ""

        for token in self.model(
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=["</s>", "[INST]"],
            stream=True
        ):
            text = token["choices"][0]["text"]
            full_response += text
            yield text

        # Mémorise l'échange complet à la fin
        self.history.append((user_text, full_response.strip()))
