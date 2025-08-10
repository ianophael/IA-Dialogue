# chat_runtime.py
from __future__ import annotations

from typing import List, TypedDict
from dataclasses import dataclass
import os
import sys

from openai import OpenAI


class ChatMessage(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class ChatConfig:
    model: str = "gpt-4.1-mini"  # change selon tes besoins
    temperature: float = 0.2


def run_interactive(config: ChatConfig) -> None:
    """Boucle REPL: tu tapes un prompt au runtime, l'API répond."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    history: List[ChatMessage] = [
        {"role": "system", "content": "Tu es un assistant utile et concis."}
    ]

    print("Tape un prompt (ligne vide pour quitter).")
    while True:
        user_text = input("Vous: ").strip()
        if not user_text:
            break

        history.append({"role": "user", "content": user_text})
        resp = client.chat.completions.create(
            model=config.model,
            messages=history,
            temperature=config.temperature,
        )
        answer = resp.choices[0].message.content or ""
        print(f"Assistant: {answer}\n")
        history.append({"role": "assistant", "content": answer})


def run_one_shot(prompt: str, config: ChatConfig) -> str:
    """Appel simple si tu veux fournir le prompt par argument CLI."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    messages: List[ChatMessage] = [
        {"role": "system", "content": "Tu es un assistant utile et concis."},
        {"role": "user", "content": prompt},
    ]
    resp = client.chat.completions.create(
        model=config.model,
        messages=messages,
        temperature=config.temperature,
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    cfg = ChatConfig()
    if len(sys.argv) > 1:
        print(run_one_shot(" ".join(sys.argv[1:]), cfg))
    else:
        run_interactive(cfg)
