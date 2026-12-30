
import pytest
from pydantic import ValidationError

from app.schemas import AskRequest


def test_ask_request_accepts_valid_question():
    request = AskRequest(question="Summarise the research notes", top_k=3)
    assert request.top_k == 3


def test_ask_request_rejects_short_question():
    with pytest.raises(ValidationError):
        AskRequest(question="hi")


def test_ask_request_rejects_out_of_range_top_k():
    with pytest.raises(ValidationError):
        AskRequest(question="Explain RAG", top_k=50)
