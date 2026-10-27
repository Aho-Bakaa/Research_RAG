"""Scientific RAG configuration and tokenizer identity."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Callable

VALID_CONTEXT_POLICIES = (
    'focal_only',
    'parent_expansion',
    'query_ranked_parent',
    'reranked_pool_fill',
    'mmr_pool_fill',
    'dependency_bundle',
)

VALID_DEPENDENCY_MODES = (
    'automatic',
    'local_window',
    'shuffled',
    'oracle',
)

VALID_EVIDENCE_POLICIES = (
    'all_focal',
    'top_k_chunks',
    'paragraph_calibrated',
)

ENCODER_TOKENIZER_PATTERNS = (
    'bge-',
    'minilm',
    'bert',
    'roberta',
    'deberta',
    'electra',
    'specter',
    'scibert',
    'e5-',
    'gte-',
    'mpnet',
    'contriever',
)


@dataclass(frozen=True)
class RAGConfig:
    dense_model: str = 'BAAI/bge-small-en-v1.5'
    reranker_model: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    dense_revision: str | None = None
    reranker_revision: str | None = None
    retrieval_k: int = 30
    rerank_k: int = 30
    evidence_k: int = 5
    context_budget: int = 2048
    gate_threshold: float | None = None
    expand_parents: bool = True
    context_policy: str = 'parent_expansion'
    dependency_mode: str = 'automatic'
    evidence_selection_policy: str = 'all_focal'
    citation_top_k: int = 2
    citation_min_logit: float = -1.0
    citation_margin: float = 2.5
    max_citation_paragraphs: int = 3
    mmr_lambda: float = 0.75
    dense_rrf_weight: float = 1.0
    sparse_rrf_weight: float = 0.85
    max_encoder_tokens: int = 480
    allow_paper_id_boost: bool = False
    query_instruction: str = 'Represent this sentence for searching relevant passages: '

    def __post_init__(self):
        if min(self.retrieval_k, self.rerank_k, self.evidence_k, self.context_budget) <= 0:
            raise ValueError('All sizes must be positive')
        if self.rerank_k > self.retrieval_k:
            raise ValueError('rerank_k must not exceed retrieval_k')
        if self.evidence_k > self.rerank_k:
            raise ValueError('evidence_k must not exceed rerank_k')
        if self.context_policy not in VALID_CONTEXT_POLICIES:
            raise ValueError(f'Unsupported context_policy: {self.context_policy!r}')
        if self.dependency_mode not in VALID_DEPENDENCY_MODES:
            raise ValueError(f'Unsupported dependency_mode: {self.dependency_mode!r}')
        if self.evidence_selection_policy not in VALID_EVIDENCE_POLICIES:
            raise ValueError(f'Unsupported evidence_selection_policy: {self.evidence_selection_policy!r}')
        if self.citation_top_k <= 0 or self.max_citation_paragraphs <= 0:
            raise ValueError('Citation limits must be positive')
        if not (0.0 <= self.mmr_lambda <= 1.0):
            raise ValueError('mmr_lambda must be in [0.0, 1.0]')
        if self.max_encoder_tokens <= 0:
            raise ValueError('max_encoder_tokens must be positive')

    def to_dict(self):
        return asdict(self)


def default_subword_token_counter(text: str) -> int:
    """Deterministic subword-approximating token counter for offline/unit-test use."""
    if not text:
        return 0
    tokens = re.findall(r'\w+|[^\w\s]', text)
    # Scientific text averages ~1.25 subwords per word/symbol token
    extra_subwords = sum(max(0, (len(t) - 5) // 4) for t in tokens if t.isalnum())
    return len(tokens) + extra_subwords


def is_proxy_tokenizer(
    name: str,
    tokenizer_role: str | None = None,
    reader_model: str | None = None,
) -> bool:
    """Determine whether a tokenizer specification is a proxy for the downstream reader LLM.

    Fixes the manifest provenance issue where encoder tokenizers (e.g. hf:BAAI/bge-small-en-v1.5)
    were previously mislabeled as non-proxy simply because they started with 'hf:'.
    """
    if tokenizer_role is not None:
        if tokenizer_role not in ('proxy', 'reader'):
            raise ValueError("tokenizer_role must be 'proxy' or 'reader'")
        if tokenizer_role == 'proxy':
            return True

    if name.startswith(('tiktoken:', 'approx:')):
        return True

    if name.startswith('hf:'):
        hf_name = name[3:].strip().lower()
        # Encoder-only embedding/reranker tokenizers are always proxies for generative readers
        if any(pat in hf_name for pat in ENCODER_TOKENIZER_PATTERNS):
            return True
        if reader_model:
            reader_norm = reader_model.strip().lower()
            # If reader model family differs from HF tokenizer family, it is still a proxy
            hf_base = hf_name.split('/')[-1].split('-')[0]
            if hf_base and hf_base not in reader_norm:
                return True
        if tokenizer_role == 'reader':
            return False
        # Without an explicit reader role and matching reader model, treat as proxy
        return True

    return True


def load_token_counter(name: str) -> Callable[[str], int]:
    if name.startswith('hf:'):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name[3:])
        # Counting context is not an encoder forward pass and must not truncate it.
        tok.model_max_length = 10**12
        return lambda text: len(tok.encode(text, add_special_tokens=False))
    if name.startswith('tiktoken:'):
        import tiktoken
        enc = tiktoken.get_encoding(name.split(':', 1)[1])
        return lambda text: len(enc.encode(text, disallowed_special=()))
    if name in ('approx:subword', 'approx:default'):
        return default_subword_token_counter
    raise ValueError('Specify hf:<reader tokenizer>, tiktoken:<encoding> (explicit proxy), or approx:subword')
