"""Self-RAG style adaptive retrieval gate and message tone classifier (Asai et al., 2023)."""

import json
import logging

from openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)

_client = OpenAI(api_key=settings.openai_api_key)

_RETRIEVAL_GATE_PROMPT = """You are a retrieval decision system for a knowledge base assistant.

Your job is to decide whether the following user question requires looking up external
documents from a knowledge base to answer correctly.

Answer YES if the question:
- Asks about specific business policies, prices, hours, procedures, or rules
- Requires factual information that may be stored in documents
- References services, products, or processes that need to be verified

Answer NO if the question:
- Is general knowledge that any LLM already knows
- Is conversational, casual, or a follow-up to previous chat
- Can be answered from the conversation history provided
- Is a greeting, thank you, or social message

Conversation history:
{history}

Question: {question}

Respond with ONLY a JSON object: {{"needs_retrieval": true}} or {{"needs_retrieval": false}}
"""


def retrieval_needed(question: str, conversation_history: str = "") -> bool:
    """Return True if the question requires Qdrant lookup, or False to answer directly."""
    try:
        response = _client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "user",
                    "content": _RETRIEVAL_GATE_PROMPT.format(
                        history=conversation_history or "None",
                        question=question,
                    ),
                }
            ],
            temperature=0,
            max_tokens=20,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        decision = result.get("needs_retrieval", True)
        logger.info(f"Retrieval gate: {'RETRIEVE' if decision else 'SKIP'} for: {question[:60]}")
        return bool(decision)

    except Exception as e:
        logger.error(f"Retrieval gate failed: {e}. Defaulting to retrieve=True.")
        return True


_TONE_DETECTION_PROMPT = """Classify the communication tone of the following WhatsApp message.
Return your answer as JSON.

Choose exactly one:
- "formal"      → professional, structured, uses formal vocabulary, polite distance
- "semi_formal" → friendly but professional, business-casual, measured warmth
- "casual"      → relaxed, colloquial, informal, may use contractions or slang

Message: "{message}"

Respond with ONLY: {{"tone": "formal"}} or {{"tone": "semi_formal"}} or {{"tone": "casual"}}
"""


def detect_tone(message: str) -> str:
    """Classify an incoming message as 'formal', 'semi_formal', or 'casual'."""
    try:
        response = _client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "user",
                    "content": _TONE_DETECTION_PROMPT.format(message=message),
                }
            ],
            temperature=0,
            max_tokens=20,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        tone = result.get("tone", "semi_formal")
        if tone not in ("formal", "semi_formal", "casual"):
            tone = "semi_formal"
        return tone

    except Exception as e:
        logger.error(f"Tone detection failed: {e}")
        return "semi_formal"
