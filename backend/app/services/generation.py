"""Build the grounded prompt, call the Ollama LLM and attach citations."""
import logging
import re

import httpx
import ollama

from app.services.retrieval import Chunk, RetrievalResult

logger = logging.getLogger(__name__)

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
UNCITED_NOTE = (
    "(The model did not cite a passage. Check the retrieved sources before relying on this answer.)"
)


class LLMUnavailableError(RuntimeError):
    """Ollama cannot be reached, the model is missing, or the request failed."""


class Generator:
    def __init__(self, client: ollama.Client, model: str, config: dict):
        self.client = client
        self.model = model
        self.config = config

    def is_available(self) -> bool:
        try:
            self.client.show(self.model)
            return True
        except Exception as exc:  # a health probe must never crash the server
            logger.debug("Ollama check failed: %s", exc)
            return False

    def build_messages(self, question: str, chunks: list[Chunk]) -> list[dict]:
        context = "\n\n".join(
            f"[{n}] (source: {c.source}, {c.section})\n{c.text}" for n, c in enumerate(chunks, 1)
        )
        return [
            {"role": "system", "content": self.config["system_prompt"]},
            {
                "role": "user",
                "content": self.config["user_template"].format(context=context, question=question),
            },
        ]

    @staticmethod
    def label(number: int, chunk: Chunk) -> str:
        return f"[{number}] {chunk.source} ({chunk.section}), chunk {chunk.id.rsplit('#', 1)[1]}"

    def answer(
        self, question: str, retrieval: RetrievalResult, min_similarity: float
    ) -> tuple[str, list[str]]:
        refusal = self.config["refusal_message"]
        chunks = retrieval.chunks
        if not chunks or retrieval.best_similarity < min_similarity:
            logger.info("Refused: best similarity %.3f below threshold", retrieval.best_similarity)
            return refusal, []

        try:
            reply = self.client.chat(
                model=self.model,
                messages=self.build_messages(question, chunks),
                options={"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 400},
            )
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError) as exc:
            logger.error("Ollama request failed: %s", exc)
            raise LLMUnavailableError(
                f"The language model is unavailable. Check that Ollama is running and that "
                f"'{self.model}' has been pulled."
            ) from exc

        return self.ground(reply["message"]["content"].strip(), chunks)

    def ground(self, text: str, chunks: list[Chunk]) -> tuple[str, list[str]]:
        """Strip invalid citation numbers and map the valid ones to their sources."""
        refusal = self.config["refusal_message"]
        cited: set[int] = set()

        def keep_valid(match: re.Match) -> str:
            numbers = [int(x) for x in match.group(1).split(",") if 1 <= int(x) <= len(chunks)]
            cited.update(numbers)
            return "".join(f"[{n}]" for n in numbers)

        text = CITATION.sub(keep_valid, text).strip()
        if not text or refusal.lower().rstrip(".") in text.lower():
            return refusal, []
        if cited:
            return text, [self.label(n, chunks[n - 1]) for n in sorted(cited)]
        return (
            f"{text}\n\n{UNCITED_NOTE}",
            [self.label(n, c) for n, c in enumerate(chunks, 1)],
        )
