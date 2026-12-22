# SPDX-License-Identifier: MIT
"""pqx-metal: Native Apple Silicon Metal & MLX backend for PQX v1.0 UTQ1."""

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

__all__ = [
    "CANONICAL_BOOK_1021_SHA256",
    "UTQ1_MAGIC",
    "UTQ1_RATES",
    "UTQ1_VALID_K2",
    "utq1_codeword_book_1021",
    "utq1_codeword_sweep_65536",
    "utq1_decode_cpu",
    "utq1_gemv_cpu",
    "utq1_moe_cpu",
    "utq1_prefill_h16_cpu",
]
