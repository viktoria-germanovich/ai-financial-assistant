from fastapi import Request

from .config import settings
from .llm import OpenAIService
from .protocols import DocumentServiceProtocol
from .services import DocumentService


def get_document_service(
    request: Request,
) -> DocumentServiceProtocol:
    client = request.app.state.openai_client

    llm = OpenAIService(
        client=client,
        model=settings.openai_model,
    )

    return DocumentService(llm=llm)
