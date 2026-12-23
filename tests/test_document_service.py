from datetime import date
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from ai_financial_assistant.protocols import LLMProviderProtocol
from ai_financial_assistant.repositories.document import DocumentRepository
from ai_financial_assistant.schemas import (
    DocumentRequest,
    DocumentType,
    ExtractedFinancialData,
)
from ai_financial_assistant.services import DocumentService


@pytest.fixture
def document() -> DocumentRequest:
    return DocumentRequest(
        title="Invoice #001",
        content="Invoice from Apple. Total: 1500 PLN.",
        document_type=DocumentType.INVOICE,
    )


def sample_financial_data() -> ExtractedFinancialData:
    return ExtractedFinancialData(
        supplier="Apple",
        total_amount=Decimal("1500"),
        currency="PLN",
        vat_rate=Decimal("23"),
        invoice_date=date(2026, 12, 21),
    )


@pytest.fixture
def repository() -> AsyncMock:
    mock = AsyncMock(spec=DocumentRepository)
    mock.create.side_effect = lambda document: document
    return mock


class MockLLMProvider:
    async def extract_financial_data(
        self,
        content: str,
    ) -> ExtractedFinancialData:
        return sample_financial_data()


@pytest.mark.asyncio
async def test_process_document(
    document: DocumentRequest,
    repository: AsyncMock,
) -> None:
    llm = MockLLMProvider()
    service = DocumentService(
        llm=llm,
        document_repository=repository,
    )

    result = await service.process_document(document)

    assert result.status == "processed"
    assert result.title == document.title
    assert result.document_type == document.document_type
    assert result.id
    assert result.extracted_data is not None
    assert result.extracted_data.supplier == "Apple"
    assert result.extracted_data.total_amount == Decimal("1500")
    assert result.extracted_data.currency == "PLN"

    repository.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_document_calls_llm(
    document: DocumentRequest,
    repository: AsyncMock,
) -> None:
    llm = AsyncMock(spec=LLMProviderProtocol)
    llm.extract_financial_data.return_value = sample_financial_data()

    service = DocumentService(
        llm=llm,
        document_repository=repository,
    )

    result = await service.process_document(document)

    llm.extract_financial_data.assert_awaited_once_with(document.content)
    assert result.extracted_data == llm.extract_financial_data.return_value
    repository.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_document_when_llm_fails(
    document: DocumentRequest,
    repository: AsyncMock,
) -> None:
    llm = AsyncMock(spec=LLMProviderProtocol)
    llm.extract_financial_data.side_effect = TimeoutError("LLM request timed out")

    service = DocumentService(
        llm=llm,
        document_repository=repository,
    )

    with pytest.raises(
        TimeoutError,
        match="LLM request timed out",
    ):
        await service.process_document(document)

    llm.extract_financial_data.assert_awaited_once_with(document.content)
    repository.create.assert_not_awaited()
