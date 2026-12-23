from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, Field


class DocumentType(str, Enum):  # noqa: UP042
    INVOICE = "invoice"
    RECEIPT = "receipt"
    BANK_STATEMENT = "bank_statement"


class DocumentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=10)
    document_type: DocumentType


class ExtractedFinancialData(BaseModel):
    supplier: str | None
    total_amount: Decimal | None
    currency: str | None
    vat_rate: Decimal | None
    invoice_date: date | None


class DocumentResponse(BaseModel):
    id: str
    title: str
    document_type: DocumentType
    status: str
    extracted_data: ExtractedFinancialData | None = None
