# app/core/chunking.py
from typing import List
import nltk
nltk.download("punkt", quiet=True)
from nltk.tokenize import sent_tokenize

def chunk_by_fixed(text: str, max_chars: int = 1000, overlap: int = 200) -> List[str]:
    """
    Simple char-based chunker with overlap.
    Good baseline: predictable chunk sizes.
    """
    if max_chars <= overlap:
        raise ValueError("max_chars must be > overlap")
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + max_chars, text_len)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end == text_len:
            break
        start = end - overlap
    return [c for c in chunks if c]

def chunk_by_sentences(text: str, max_chars: int = 1000) -> List[str]:
    """
    Sentence-aware chunking: collect sentences until reaching max_chars.
    Preserves sentence boundaries (semantic chunking).
    """
    sents = sent_tokenize(text)
    chunks = []
    current = []
    curr_len = 0
    for s in sents:
        if curr_len + len(s) + 1 <= max_chars:
            current.append(s)
            curr_len += len(s) + 1
        else:
            if current:
                chunks.append(" ".join(current))
            current = [s]
            curr_len = len(s) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks
