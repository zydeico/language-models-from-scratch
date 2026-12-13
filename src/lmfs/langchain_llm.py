"""Use your lmfs model inside LangChain (optional dependency).

    from lmfs.langchain_llm import LMFSChatModel
    llm = LMFSChatModel(checkpoint="checkpoints/last.pt",
                        tokenizer_path="checkpoints/tokenizer.json")
    llm.invoke("Explain attention like I am five.")
Works with chains, agents and RAG retrievers like any LangChain chat model.
"""
from __future__ import annotations

try:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    _HAS_LANGCHAIN = True
except ImportError:  # guard: repo must import without langchain installed
    _HAS_LANGCHAIN = False
    BaseChatModel = object  # type: ignore

class LMFSChatModel(BaseChatModel):  # type: ignore[valid-type,misc]
    checkpoint: str = "checkpoints/last.pt"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    max_new_tokens: int = 128
    temperature: float = 0.7

    def _load(self):
        if not _HAS_LANGCHAIN:
            raise ImportError("Install langchain-core: pip install 'lmfs[langchain]'")
        if not hasattr(self, "_model"):
            import torch
            from .config import ModelConfig
            from .model import LanguageModel
            from .tokenizer import BPETokenizer
            from .train import load_checkpoint
            self._tok = BPETokenizer.load(self.tokenizer_path)
            ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            self._model = LanguageModel(ModelConfig(**ckpt["model_config"]))
            load_checkpoint(self.checkpoint, self._model); self._model.eval()
        return self._model, self._tok

    @property
    def _llm_type(self) -> str:
        return "lmfs"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        import torch
        from .sft import format_chat
        model, tok = self._load()
        system = next((m.content for m in messages if m.type == "system"), "You are a helpful assistant.")
        user = next((m.content for m in reversed(messages) if m.type == "human"), "")
        prompt = format_chat(system, user, "")
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
        out = model.generate(ids, max_new_tokens=self.max_new_tokens, temperature=self.temperature)
        text = tok.decode(out[0].tolist()[len(ids[0]):]).split("<|endoftext|>")[0]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
