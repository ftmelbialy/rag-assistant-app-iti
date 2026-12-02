import logging
import time

from fastapi import APIRouter, HTTPException, Request

from app.schemas.query import HealthResponse, QueryRequest, QueryResponse
from app.services.generation import LLMUnavailableError

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    generator = request.app.state.generator
    available = generator.is_available()
    return HealthResponse(
        status="ok" if available else "degraded",
        chunks=len(request.app.state.retriever),
        llm_model=generator.model,
        llm_available=available,
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={503: {"description": "The language model is unavailable"}},
)
def query(payload: QueryRequest, request: Request) -> QueryResponse:
    # A plain "def" route: FastAPI runs it in a thread pool, so a slow LLM does not block the server.
    state = request.app.state
    started = time.perf_counter()
    retrieval = state.retriever.retrieve(payload.question, state.top_k)
    try:
        answer, sources = state.generator.answer(payload.question, retrieval, state.min_similarity)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    logger.info("Answered in %.1fs with %d sources", time.perf_counter() - started, len(sources))
    return QueryResponse(answer=answer, sources=sources)
