from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"question": "How does the k-means clustering algorithm work?"}}
    )

    question: Question


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


class HealthResponse(BaseModel):
    status: str
    chunks: int
    llm_model: str
    llm_available: bool
