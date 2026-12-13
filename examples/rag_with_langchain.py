#!/usr/bin/env python3
"""RAG with your own model + LangChain: retrieve, stuff, answer.
Author: Daniel Vázquez. Requires: pip install 'lmfs[langchain]'"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.langchain_llm import LMFSChatModel

DOCUMENTS = [
    "T4 registers workdays from a phone or WhatsApp, with no time-clock hardware.",
    "Reevo Rewards is a customer-data and loyalty platform for cafes.",
    "The capital of France is Paris. The capital of Brazil is Brasília.",
]

def retrieve(question: str, k: int = 2) -> list[str]:
    """Toy keyword retriever; swap for FAISS/Chroma embeddings in production."""
    words = set(question.lower().split())
    scored = sorted(DOCUMENTS, key=lambda d: -len(words & set(d.lower().split())))
    return scored[:k]

def main():
    llm = LMFSChatModel(checkpoint="checkpoints/last.pt", tokenizer_path="checkpoints/tokenizer.json")
    question = "How does T4 register workdays?"
    context = "\n".join(retrieve(question))
    prompt = f"Answer using only this context:\n{context}\n\nQuestion: {question}"
    print(llm.invoke(prompt).content)

if __name__ == "__main__":
    main()
