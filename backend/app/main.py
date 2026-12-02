"""FastAPI entry point: loads the vector store and LLM client once at startup."""
import logging
from contextlib import asynccontextmanager

import ollama
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.query import router
from app.core.config import get_settings
from app.services.generation import Generator
from app.services.retrieval import Retriever
from app.utils.logging_config import setup_logging

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = Retriever(settings.vector_store_path)
    config = retriever.config
    client = ollama.Client(host=settings.ollama_base_url, timeout=settings.ollama_timeout)
    generator = Generator(client, settings.ollama_model or config["llm_model"], config)

    app.state.retriever = retriever
    app.state.generator = generator
    app.state.top_k = settings.top_k or config["top_k"]
    app.state.min_similarity = (
        config["min_similarity"] if settings.min_similarity is None else settings.min_similarity
    )
    logger.info("Loaded %d chunks; LLM model: %s", len(retriever), generator.model)
    if not generator.is_available():
        logger.warning("Ollama or model '%s' is not available yet", generator.model)
    yield


app = FastAPI(title="AI/ML Study Assistant", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(router)
