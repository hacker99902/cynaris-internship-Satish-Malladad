
from pathlib import Path

from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import APP_NAME, OLLAMA_MODEL
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from app.llm.ollama_client import ollama_client
from app.memory.database import (
    initialize_database,
    create_conversation,
    save_message,
    get_conversation_history,
    conversation_exists,
    get_all_conversations,
    rename_conversation,
    delete_conversation,
)
from app.memory.semantic_memory import (
    store_memory,
    search_memories,
)


# --------------------------------------------------
# Frontend Directory
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title=APP_NAME,
    description="A locally running AI assistant powered by Ollama",
    version="1.0.0",
)


# --------------------------------------------------
# CORS Configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Root Endpoint
# --------------------------------------------------

@app.get("/")
async def root():
    return {
        "message": "Local AI Assistant API is running"
    }


# --------------------------------------------------
# Startup
# --------------------------------------------------

@app.on_event("startup")
async def startup():
    initialize_database()


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_check():

    connected = await ollama_client.check_connection()

    return HealthResponse(
        status="healthy" if connected else "degraded",
        ollama_connected=connected,
        model=OLLAMA_MODEL,
    )


# --------------------------------------------------
# Chat Endpoint
# --------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    try:

        if request.conversation_id is None:

            conversation_id = create_conversation(
                request.message[:50]
            )

            history = []

        else:

            conversation_id = request.conversation_id

            if not conversation_exists(conversation_id):
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found"
                )

            history = get_conversation_history(
                conversation_id
            )

        # Retrieve semantic memories

        memories = search_memories(
            request.message,
            top_k=3
        )

        memories = [
            memory for memory in memories
            if memory["similarity"] >= 0.35
        ]

        # Generate response

        answer = await ollama_client.generate_response(
            request.message,
            history,
            memories
        )

        # Save messages

        save_message(
            conversation_id,
            "user",
            request.message
        )

        save_message(
            conversation_id,
            "assistant",
            answer
        )

        # Store semantic memory

        store_memory(
            request.message,
            conversation_id
        )

        return ChatResponse(
            response=answer,
            model=OLLAMA_MODEL,
            conversation_id=conversation_id,
            success=True,
        )

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to generate response: {str(error)}",
        )


# --------------------------------------------------
# Get All Conversations
# --------------------------------------------------

@app.get("/conversations")
async def list_conversations():

    try:

        conversations = get_all_conversations()

        return {
            "success": True,
            "total": len(conversations),
            "conversations": conversations,
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve conversations: {str(error)}",
        )


# --------------------------------------------------
# Get Conversation Messages
# --------------------------------------------------

@app.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages(conversation_id: int):

    if not conversation_exists(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    try:

        messages = get_conversation_history(conversation_id)

        return {
            "success": True,
            "conversation_id": conversation_id,
            "total": len(messages),
            "messages": messages,
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve messages: {str(error)}",
        )


# --------------------------------------------------
# Rename Conversation
# --------------------------------------------------

@app.put("/conversations/{conversation_id}")
async def update_conversation_title(
    conversation_id: int,
    title: str = Body(..., embed=True)
):

    title = title.strip()

    if not title:
        raise HTTPException(
            status_code=400,
            detail="Conversation title cannot be empty"
        )

    if len(title) > 100:
        raise HTTPException(
            status_code=400,
            detail="Title cannot exceed 100 characters"
        )

    updated = rename_conversation(
        conversation_id,
        title
    )

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    return {
        "success": True,
        "message": "Conversation renamed successfully",
        "conversation_id": conversation_id,
        "title": title
    }


# --------------------------------------------------
# Delete Conversation
# --------------------------------------------------

@app.delete("/conversations/{conversation_id}")
async def remove_conversation(conversation_id: int):

    deleted = delete_conversation(conversation_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    return {
        "success": True,
        "message": "Conversation deleted successfully",
        "conversation_id": conversation_id
    }


# --------------------------------------------------
# Serve Frontend
# IMPORTANT: Keep this mount LAST.
# --------------------------------------------------

app.mount(
    "/app",
    StaticFiles(
        directory=str(FRONTEND_DIR),
        html=True
    ),
    name="frontend"
)
