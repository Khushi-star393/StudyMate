
from typing import List, Dict
from .config import settings

# watsonx_ai SDK
from watsonx_ai import Credentials, Model

SYSTEM_PROMPT = """You are StudyMate, an academic assistant.
Answer the question strictly using the provided context snippets.
If the answer cannot be derived from the context, say so explicitly.
Cite the snippets by their chunk numbers where relevant."""

def _build_prompt(question: str, retrieved: List[Dict]) -> str:
    context = []

    for r in retrieved:
        # include chunk id for traceability
        context.append(f"[chunk {r.get('chunk_id', '?')}]\n{r['text']}")

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context Snippets (most relevant first):\n\n"
        + "\n\n".join(context[:10])
        + "\n\nQuestion: " + question + "\nAnswer:"
    )
    return prompt

def generate_answer(question: str, retrieved: List[Dict], max_new_tokens: int = 300) -> str:
    if not settings.is_watsonx_ready:
        raise RuntimeError("IBM watsonx credentials are missing. Please set IBM_API_KEY, IBM_PROJECT_ID, and IBM_URL in .env.")

    credentials = Credentials(
        api_key=settings.ibm_api_key,
        url=settings.ibm_url,
    )

    model = Model(
        model_id=settings.model_id,
        credentials=credentials,
        params={
            "max_new_tokens": max_new_tokens,
            "decoding_method": "greedy",
            "temperature": 0.5,
        },
        project_id=settings.ibm_project_id,
    )

    prompt = _build_prompt(question, retrieved)
    response = model.generate_text(prompt=prompt)
    # SDK returns plain text in most recent versions
    return response.strip()
