
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        description="Message sent by the user"
    )

    conversation_id: int | None = Field(
        default=None,
        gt=0,
        description="Existing conversation ID. Leave empty to create a new conversation."
    )

class ChatResponse(BaseModel):
    response: str
    model: str
    conversation_id: int
    success: bool


class HealthResponse(BaseModel):
    status: str
    ollama_connected: bool
    model: str
