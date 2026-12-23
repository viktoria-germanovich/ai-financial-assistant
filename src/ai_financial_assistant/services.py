from .models import Document
from .protocols import LLMProviderProtocol
from .repositories.document import DocumentRepository
from .schemas import DocumentRequest, DocumentResponse


class DocumentService:
    def __init__(
        self,
        llm: LLMProviderProtocol,
        document_repository: DocumentRepository,
    ) -> None:
        self._llm = llm
        self._document_repository = document_repository

    async def process_document(
        self,
        document: DocumentRequest,
    ) -> DocumentResponse:
        extracted_data = await self._llm.extract_financial_data(document.content)

        db_document = Document(
            title=document.title,
            document_type=document.document_type.value,
            status="processed",
            extracted_data=(
                extracted_data.model_dump(mode="json") if extracted_data else None
            ),
        )

        saved_document = await self._document_repository.create(db_document)

        return DocumentResponse(
            id=str(saved_document.id),
            title=saved_document.title,
            document_type=document.document_type,
            status=saved_document.status,
            extracted_data=extracted_data,
        )
