from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from .dependencies import get_document_service
from .exceptions import (
    LLMError,
    LLMExtractionError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from .protocols import DocumentServiceProtocol
from .schemas import DocumentRequest, DocumentResponse

app = FastAPI(
    title="AI Financial Document Assistant",
    version="1.0.0",
)


@app.exception_handler(LLMError)
async def llm_exception_handler(
    request: Request,
    exc: LLMError,
) -> JSONResponse:
    if isinstance(exc, LLMTimeoutError):
        status_code = 504
    elif isinstance(exc, (LLMRateLimitError, LLMUnavailableError)):
        status_code = 503
    elif isinstance(exc, LLMExtractionError):
        status_code = 502
    else:
        status_code = 500

    return JSONResponse(
        status_code=status_code,
        content={
            "error": type(exc).__name__,
            "detail": str(exc),
        },
    )


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
async def info() -> dict[str, str]:
    return {"name": app.title, "version": app.version}


@app.post("/documents", status_code=201)
async def create_document(
    document: DocumentRequest,
    service: Annotated[
        DocumentServiceProtocol,
        Depends(get_document_service),
    ],
) -> DocumentResponse:
    return await service.process_document(document)
