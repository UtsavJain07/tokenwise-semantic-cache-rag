"""Two-layer answer cache: L1 exact (normalized query) + L2 semantic (Redis vector search + verifier)."""

from tokenwise.cache.abbrev import expand_abbreviations
from tokenwise.cache.factory import DisabledCache, build_cache, build_verifier, make_redis
from tokenwise.cache.memory import InMemoryCache
from tokenwise.cache.policy import DefaultWritePolicy
from tokenwise.cache.service import TwoLayerCache
from tokenwise.cache.verifier import CrossEncoderVerifier, IdentityVerifier

__all__ = [
    "CrossEncoderVerifier",
    "DefaultWritePolicy",
    "DisabledCache",
    "IdentityVerifier",
    "InMemoryCache",
    "TwoLayerCache",
    "build_cache",
    "build_verifier",
    "expand_abbreviations",
    "make_redis",
]
