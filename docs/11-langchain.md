# 11 · Using your model with LangChain

## The intuition

LangChain is plumbing: prompts, retrievers, tools, agents. Your model
is the brain at the end of the pipes. This repo wraps the lmfs model as
a standard LangChain chat model, so every chain/agent/RAG pattern works
unchanged — with a model you own, running offline.

## Install

```bash
pip install "lmfs[langchain]"   # langchain-core
```

## The wrapper

`src/lmfs/langchain_llm.py` implements `LMFSChatModel(BaseChatModel)`:
it formats messages with the SFT chat template, generates with the KV
cache, and returns an `AIMessage`. Optional-import guarded: the repo
imports fine without LangChain installed.

```python
from lmfs.langchain_llm import LMFSChatModel

llm = LMFSChatModel(checkpoint="checkpoints/last.pt",
                    tokenizer_path="checkpoints/tokenizer.json")
print(llm.invoke("Explain attention like I am five.").content)
```

## Chains (LCEL)

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chain = ChatPromptTemplate.from_template(
    "Answer in one sentence: {question}") | llm | StrOutputParser()
chain.invoke({"question": "Why is the sky blue?"})
```

## RAG: retrieval-augmented generation

Retrieve relevant documents, stuff them into the prompt, answer grounded
in your data — the pattern that lets a 350M SLM answer company questions
without memorizing them. Runnable toy version (keyword retriever, swap
in FAISS/Chroma + embeddings for production):

```bash
python3 examples/rag_with_langchain.py
```

## Agents and tools

With a chat-model interface, LangChain agents can call your model for
tool selection. Small models need constrained prompts and few tools;
validate tool-call JSON before executing anything. For production
agents, pair the SLM (fast, private) with escalation to a larger model
on low confidence.

## Expected behavior

- Same checkpoint, same answers as `scripts/generate.py` (temperature aside).
- Works offline; no API keys; data never leaves your machine.
- Swap `LMFSChatModel` for any hosted model later without touching chains.
