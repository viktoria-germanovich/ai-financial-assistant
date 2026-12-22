from typing import Protocol

from .schemas import (
    DocumentRequest,
    DocumentResponse,
    ExtractedFinancialData,
)


class DocumentServiceProtocol(Protocol):
    async def process_document(
        self,
        document: DocumentRequest,
    ) -> DocumentResponse:
        ...


class LLMProviderProtocol(Protocol):
    async def extract_financial_data(
        self,
        content: str,
    ) -> ExtractedFinancialData:
        ...
