"""HMAC-SHA256 evidence sealing and cryptographic verification (Feature 24)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
from typing import Any, Tuple


KEY_ID_LABEL = b"mission-lab.key-id.v1"


def canonical_serialize(payload: Any) -> str:
    """Serializes payload to canonical sorted JSON string without whitespace (F24)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_key_id(secret_key: bytes) -> str:
    """Computes deterministic 64-char hex key fingerprint without exposing secret key bytes."""
    if not isinstance(secret_key, (bytes, bytearray)) or len(secret_key) == 0:
        raise ValueError("secret_key must be non-empty bytes")
    return hmac.new(bytes(secret_key), KEY_ID_LABEL, hashlib.sha256).hexdigest()


def canonical_json_seal(payload: dict[str, Any], secret_key: bytes) -> Tuple[str, str, str]:
    """Generates canonical serialized JSON, SHA-256 digest, and HMAC-SHA256 signature (F24)."""
    if not isinstance(secret_key, (bytes, bytearray)) or len(secret_key) == 0:
        raise ValueError("secret_key must be non-empty bytes")
    canonical_str = canonical_serialize(payload)
    payload_bytes = canonical_str.encode("utf-8")
    sha256_digest = hashlib.sha256(payload_bytes).hexdigest()
    signature = hmac.new(bytes(secret_key), payload_bytes, hashlib.sha256).hexdigest()
    return canonical_str, sha256_digest, signature


def verify_json_seal(canonical_str: str, signature: str, secret_key: bytes) -> bool:
    """Verifies HMAC signature against canonical payload string (F24)."""
    if not isinstance(secret_key, (bytes, bytearray)) or len(secret_key) == 0:
        return False
    if not isinstance(canonical_str, str) or not isinstance(signature, str):
        return False
    expected_sig = hmac.new(bytes(secret_key), canonical_str.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected_sig)


@dataclass(frozen=True)
class EvidenceSeal:
    """Cryptographic evidence seal record for scan reports and verification results."""
    canonical_payload: str
    sha256_digest: str
    signature: str
    key_id: str
    algorithm: str = "hmac-sha256"

    def verify(self, secret_key: bytes) -> bool:
        """Verifies signature against secret key."""
        return verify_json_seal(self.canonical_payload, self.signature, secret_key)

    def to_dict(self) -> dict[str, str]:
        return {
            "canonical_payload": self.canonical_payload,
            "sha256_digest": self.sha256_digest,
            "signature": self.signature,
            "key_id": self.key_id,
            "algorithm": self.algorithm,
        }


def create_evidence_seal(payload: dict[str, Any], secret_key: bytes) -> EvidenceSeal:
    """Constructs an EvidenceSeal container object."""
    canon, digest, sig = canonical_json_seal(payload, secret_key)
    kid = compute_key_id(secret_key)
    return EvidenceSeal(
        canonical_payload=canon,
        sha256_digest=digest,
        signature=sig,
        key_id=kid,
    )


def verify_evidence_seal(seal: EvidenceSeal, secret_key: bytes) -> bool:
    """Verifies an EvidenceSeal container object."""
    return seal.verify(secret_key)
