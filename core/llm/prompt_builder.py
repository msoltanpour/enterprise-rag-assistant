from __future__ import annotations

from dataclasses import dataclass
from typing import List

from core.retrieval.retriever import RetrievedChunk


@dataclass
class BuiltPrompt:
    system_prompt: str
    messages: List[dict]


def build_chat_prompt(
    question: str,
    knowledge_chunks: List[RetrievedChunk],
    style_snippets: List[str],
) -> BuiltPrompt:
    facts_block_lines: List[str] = []
    citations_map: List[dict] = []

    for idx, ch in enumerate(knowledge_chunks):
        meta = ch.metadata
        # Truncate chunk text in the prompt to keep context compact for CPU
        chunk_text = ch.text.strip()[:1200]
        if meta.source_type == "pdf":
            citation = {
                "id": ch.id,
                "type": "pdf",
                "source_name": meta.source_name,
                "page": meta.page,
            }
            label = f"[{idx + 1}] PDF {meta.source_name} p.{meta.page}"
        else:
            citation = {
                "id": ch.id,
                "type": "url",
                "source_name": meta.source_name,
                "url": meta.url,
            }
            label = f"[{idx + 1}] URL {meta.url}"
        citations_map.append(citation)
        facts_block_lines.append(f"{label}\n{chunk_text}\n")

    style_block = "\n\n".join(style_snippets) if style_snippets else ""

    system_prompt = (
        "You are an enterprise knowledge assistant.\n"
        "You must answer ONLY using the provided FACTS CONTEXT.\n"
        "If the answer is not supported by the FACTS CONTEXT, reply exactly with:\n"
        "\"I don't know based on the provided sources.\"\n"
        "You must include explicit citations in every answer. Use this format:\n"
        "- For PDF: (PDF: <pdf_name>, page <page_number>)\n"
        "- For URLs: (URL: <url>)\n"
        "NEVER use STYLE CONTEXT as a source of facts; it is ONLY for tone and phrasing.\n"
    )

    user_content = (
        "FACTS CONTEXT:\n"
        f"{''.join(facts_block_lines) if facts_block_lines else '[no facts found]'}\n\n"
        "STYLE CONTEXT (tone only, not facts):\n"
        f"{style_block if style_block else '[no style context]'}\n\n"
        "User question:\n"
        f"{question}\n"
        "\n"
        "Instructions:\n"
        "- Answer the question using ONLY the FACTS CONTEXT.\n"
        "- Adopt the tone of STYLE CONTEXT if provided, but do not invent facts.\n"
        "- Include citations for every factual statement or group of statements.\n"
        "- If the answer is not supported by FACTS CONTEXT, reply exactly with the fallback line.\n"
    )

    messages = [
        {"role": "user", "content": user_content},
    ]

    return BuiltPrompt(system_prompt=system_prompt, messages=messages)

