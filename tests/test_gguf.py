import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.gguf import read_gguf_header, write_gguf

def _tiny_tensors():
    return {
        "token_embd.weight": ((16, 8), [0.01 * i for i in range(128)]),
        "blk.0.attn_q.weight": ((8, 8), [0.02 * i for i in range(64)]),
        "blk.0.attn_norm.weight": ((8,), [1.0] * 8),
        "output_norm.weight": ((8,), [1.0] * 8),
    }

def test_write_and_parse_header_f16():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tiny.gguf")
        meta = {"general.architecture": "llama", "general.name": "tiny",
                "llama.block_count": 1, "llama.rope.freq_base": 10000.0,
                "tokenizer.ggml.tokens": ["<unk>", "the", "model"]}
        result = write_gguf(path, _tiny_tensors(), meta, dtype="f16")
        assert result["tensors"] == 4 and result["bytes"] == os.path.getsize(path)
        header = read_gguf_header(path)
        assert header["magic"] == "GGUF" and header["version"] == 3
        assert header["tensor_count"] == 4
        assert header["metadata"]["general.architecture"] == "llama"
        assert header["metadata"]["llama.block_count"] == 1
        assert header["metadata"]["tokenizer.ggml.tokens"] == ["<unk>", "the", "model"]
        names = [t["name"] for t in header["tensors"]]
        assert "token_embd.weight" in names and "blk.0.attn_q.weight" in names
        # Dims are stored innermost-first (reversed vs PyTorch shape).
        embd = next(t for t in header["tensors"] if t["name"] == "token_embd.weight")
        assert embd["dims_ne"] == [8, 16] and embd["ggml_type"] == 1  # F16
        assert header["data_start"] % 32 == 0

def test_write_f32_and_shape_validation():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tiny32.gguf")
        write_gguf(path, _tiny_tensors(), {}, dtype="f32")
        header = read_gguf_header(path)
        assert all(t["ggml_type"] == 0 for t in header["tensors"])  # F32
        try:
            write_gguf(path, {"bad": ((4, 4), [1.0, 2.0])}, {}, dtype="f32")
            raise AssertionError("shape mismatch must raise")
        except ValueError:
            pass
