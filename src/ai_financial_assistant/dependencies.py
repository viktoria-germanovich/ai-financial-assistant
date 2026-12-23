from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from .config import settings
from .database import get_db_session
from .llm import OpenAIService
from .protocols import DocumentServiceProtocol
from .repositories.document import DocumentRepository
from .services import DocumentService


def get_document_service(
    request: Request,
    session: AsyncSession = Depends(get_db_session),  # noqa: B008
) -> DocumentServiceProtocol:
    client = request.app.state.openai_client

    llm = OpenAIService(
        client=client,
        model=settings.openai_model,
    )

    repository = DocumentRepository(session=session)

    return DocumentService(
        llm=llm,
        document_repository=repository,
    )
