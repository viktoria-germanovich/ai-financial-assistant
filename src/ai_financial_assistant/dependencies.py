import os
from collections.abc import AsyncIterator

from dotenv import load_dotenv
from openai import AsyncOpenAI

from .llm import OpenAIService
from .protocols import DocumentServiceProtocol
from .services import DocumentService

load_dotenv()


async def get_document_service() -> AsyncIterator[DocumentServiceProtocol]:
    async with AsyncOpenAI(
        timeout=30.0,
        max_retries=2,
    ) as client:
        llm = OpenAIService(
            client=client,
            model=os.environ["OPENAI_MODEL"],
        )

        yield DocumentService(llm=llm)
