import pytest
from fastapi.testclient import TestClient

from ai_financial_assistant.dependencies import get_document_service
from ai_financial_assistant.main import app
from ai_financial_assistant.schemas import (
    DocumentRequest,
    DocumentResponse,
)


class MockDocumentService:
    async def process_document(
        self,
        document: DocumentRequest,
    ) -> DocumentResponse:
        return DocumentResponse(
            id="test-id",
            title=document.title,
            document_type=document.document_type,
            status="processed",
        )


def test_create_document(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        app.dependency_overrides, get_document_service, lambda: MockDocumentService()
    )

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            json={
                "title": "Test invoice",
                "content": "Total amount: 1500 PLN",
                "document_type": "invoice",
            },
        )

    assert response.status_code == 201
    assert response.json()["id"] == "test-id"
    assert response.json()["status"] == "processed"
