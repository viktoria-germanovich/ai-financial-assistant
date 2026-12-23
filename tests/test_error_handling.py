from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from ai_financial_assistant.dependencies import get_document_service
from ai_financial_assistant.exceptions import (
    LLMError,
    LLMExtractionError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from ai_financial_assistant.main import app
from ai_financial_assistant.protocols import LLMProviderProtocol
from ai_financial_assistant.repositories.document import DocumentRepository
from ai_financial_assistant.services import DocumentService


@pytest.mark.parametrize(
    "exception, expected_status",
    [
        (LLMTimeoutError("Request timed out"), 504),
        (LLMRateLimitError("Rate limit exceeded"), 503),
        (LLMUnavailableError("Service unavailable"), 503),
        (LLMExtractionError("Extraction failed"), 502),
    ],
)
def test_llm_error_handling(
    exception: LLMError,
    expected_status: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = AsyncMock(spec=LLMProviderProtocol)
    llm.extract_financial_data.side_effect = exception

    repository = AsyncMock(spec=DocumentRepository)

    service = DocumentService(
        llm=llm,
        document_repository=repository,
    )

    monkeypatch.setitem(
        app.dependency_overrides,
        get_document_service,
        lambda: service,
    )

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            json={
                "title": "Invoice #001",
                "content": "Invoice from Apple. Total: 1500 PLN.",
                "document_type": "invoice",
            },
        )

    assert response.status_code == expected_status

    assert response.json() == {
        "error": type(exception).__name__,
        "detail": str(exception),
    }

    repository.create.assert_not_awaited()
