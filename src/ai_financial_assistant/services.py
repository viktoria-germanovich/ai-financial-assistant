from uuid import uuid4

from .protocols import LLMProviderProtocol
from .schemas import DocumentRequest, DocumentResponse


class DocumentService:
    def __init__(self, llm: LLMProviderProtocol) -> None:
        self._llm = llm

    async def process_document(
        self,
        document: DocumentRequest,
    ) -> DocumentResponse:
        extracted_data = await self._llm.extract_financial_data(document.content)

        return DocumentResponse(
            id=str(uuid4()),
            title=document.title,
            document_type=document.document_type,
            status="processed",
            extracted_data=extracted_data,
        )
