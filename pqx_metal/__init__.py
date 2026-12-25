# SPDX-License-Identifier: MIT
"""pqx-metal: Native Apple Silicon Metal & MLX backend for PQX v1.0 URTQ1."""

from .loader import (
    URTQ1_MARKER_SUFFIXES,
    URTQ1_QUANT_FORMATS,
    LeafDescriptor,
    PqxCheckpoint,
    PqxValidationError,
    TensorEntry,
)
from .reference import (
    CANONICAL_BOOK_1021_SHA256,
    UTQ1_MAGIC,
    UTQ1_RATES,
    UTQ1_VALID_K2,
    utq1_codeword_book_1021,
    utq1_codeword_sweep_65536,
    utq1_decode_cpu,
    utq1_gemv_cpu,
    utq1_moe_cpu,
    utq1_prefill_h16_cpu,
)
from .ring import (
    MUL1_CODEBOOK,
    PleRingTable,
    PleSidecarSpec,
    mul1_ring_decode_cpu,
    ngram_hash_cpu,
    validate_ple_sidecar_file,
)
from .tokenization import (
    HfJsonTokenizer,
    PqxTokenizer,
    Qwen4TiktokenTokenizer,
    load_tokenizer,
    split_thinking_content,
)

__all__ = [
    "CANONICAL_BOOK_1021_SHA256",
    "MUL1_CODEBOOK",
    "URTQ1_MARKER_SUFFIXES",
    "URTQ1_QUANT_FORMATS",
    "UTQ1_MAGIC",
    "UTQ1_RATES",
    "UTQ1_VALID_K2",
    "HfJsonTokenizer",
    "LeafDescriptor",
    "PleRingTable",
    "PleSidecarSpec",
    "PqxCheckpoint",
    "PqxTokenizer",
    "PqxValidationError",
    "Qwen4TiktokenTokenizer",
    "TensorEntry",
    "load_tokenizer",
    "mul1_ring_decode_cpu",
    "ngram_hash_cpu",
    "split_thinking_content",
    "utq1_codeword_book_1021",
    "utq1_codeword_sweep_65536",
    "utq1_decode_cpu",
    "utq1_gemv_cpu",
    "utq1_moe_cpu",
    "utq1_prefill_h16_cpu",
    "validate_ple_sidecar_file",
]
