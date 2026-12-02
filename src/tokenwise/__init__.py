"""TokenWise: cost- and quota-aware RAG gateway."""

import os as _os

# Keep model / tokenizer / dataset caches inside the project (defaults live in temp dirs macOS may wipe).
_os.environ.setdefault("FASTEMBED_CACHE_PATH", _os.path.abspath(".cache/fastembed"))
_os.environ.setdefault("HF_HOME", _os.path.abspath(".cache/huggingface"))
_os.environ.setdefault("TIKTOKEN_CACHE_DIR", _os.path.abspath(".cache/tiktoken"))
