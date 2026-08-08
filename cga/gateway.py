"""The gateway: one controlled path for every model call.

Three jobs, in order of how often they are skipped:

1. Route by contract. Not every byte may go to every model. The routing
   decision is a property of the data's engagement, not of the caller's
   preference.
2. Redact before egress. Secrets and PII leave once and are gone.
3. Log everything, attribute cost. If you cannot answer "what left the
   building, under which contract, at what cost", you do not have a control.

Deliberately boring and dependency-free. A gateway that is slow or noisy gets
routed around, and a control people route around is not a control.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ContractPolicy:
    """What a given engagement is contractually permitted to do."""

    engagement: str
    allowed_models: tuple[str, ...]
    allow_external: bool = True
    region: str = "any"
    redact: bool = True
    max_usd_per_day: float = 50.0


class PolicyError(RuntimeError):
    """Raised when a request is not permitted. Fail closed, always."""


DEFAULT_POLICIES: dict[str, ContractPolicy] = {
    "internal": ContractPolicy(
        engagement="internal",
        allowed_models=("frontier-large", "frontier-small", "local-8b"),
        allow_external=True,
        region="any",
        max_usd_per_day=200.0,
    ),
    # An engagement whose contract forbids third-party processing entirely.
    # Before self-hosted inference existed, engagements like this were simply
    # excluded from every capability.
    "acme-restricted": ContractPolicy(
        engagement="acme-restricted",
        allowed_models=("local-8b",),
        allow_external=False,
        region="eu",
        max_usd_per_day=20.0,
    ),
    "globex": ContractPolicy(
        engagement="globex",
        allowed_models=("frontier-small", "local-8b"),
        allow_external=True,
        region="eu",
        max_usd_per_day=40.0,
    ),
}

MODEL_IS_EXTERNAL = {
    "frontier-large": True,
    "frontier-small": True,
    "local-8b": False,
}


# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------

SECRET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}")),
    ("api_key_assign", re.compile(
        r"""(?i)\b(api[_-]?key|secret|password|token)\b\s*[:=]\s*["']([^"'\s]{8,})["']"""
    )),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
]

# Tuned by measurement, not by intuition. The first production version of this
# flagged base64 test fixtures as secrets, engineers routed around the block,
# and the fix was lowering the false positive rate rather than closing the
# bypass. Both, eventually.
ENTROPY_THRESHOLD = 4.6
ENTROPY_MIN_LEN = 24

_TOKEN = re.compile(r"[A-Za-z0-9+/=_\-]{%d,}" % ENTROPY_MIN_LEN)
_ALLOWLIST = re.compile(r"(?i)\b(lorem|example|test|sample|placeholder|xxxx)\b")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


@dataclass
class RedactionResult:
    text: str
    findings: list[dict[str, Any]] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.findings


def redact(text: str, entropy_scan: bool = True) -> RedactionResult:
    """Replace anything that looks like a credential before it leaves."""
    findings: list[dict[str, Any]] = []
    out = text

    for label, pattern in SECRET_PATTERNS:
        def _sub(m: re.Match, _label=label) -> str:
            findings.append({"kind": _label, "span": m.span(), "rule": "pattern"})
            return f"[REDACTED:{_label}]"
        out = pattern.sub(_sub, out)

    if entropy_scan:
        def _ent(m: re.Match) -> str:
            tok = m.group(0)
            if _ALLOWLIST.search(tok):
                return tok
            if shannon_entropy(tok) >= ENTROPY_THRESHOLD:
                findings.append(
                    {"kind": "high_entropy", "span": m.span(), "rule": "entropy"}
                )
                return "[REDACTED:high_entropy]"
            return tok
        out = _TOKEN.sub(_ent, out)

    return RedactionResult(text=out, findings=findings)


# --------------------------------------------------------------------------
# Audit + cost
# --------------------------------------------------------------------------

PRICING_USD_PER_MTOK = {
    "frontier-large": (3.00, 15.00),
    "frontier-small": (0.80, 4.00),
    "local-8b": (0.05, 0.05),  # amortised GPU cost, not a vendor price
}


@dataclass
class AuditRecord:
    request_id: str
    ts: float
    user: str
    team: str
    engagement: str
    model: str
    capability: str
    input_tokens: int
    output_tokens: int
    usd: float
    redactions: int
    blocked: bool = False
    reason: str | None = None


class Gateway:
    """Every model call in the system goes through here."""

    def __init__(
        self,
        policies: dict[str, ContractPolicy] | None = None,
        audit_path: str | Path | None = None,
    ) -> None:
        self.policies = dict(policies or DEFAULT_POLICIES)
        self.audit_path = Path(audit_path) if audit_path else None
        self.records: list[AuditRecord] = []
        self._spend: dict[tuple[str, str], float] = defaultdict(float)

    # -- policy ----------------------------------------------------------
    def policy_for(self, engagement: str) -> ContractPolicy:
        if engagement not in self.policies:
            raise PolicyError(f"no policy registered for engagement {engagement!r}")
        return self.policies[engagement]

    def select_model(self, engagement: str, preferred: str) -> str:
        """Downgrade to a permitted model rather than failing, where possible."""
        pol = self.policy_for(engagement)
        if preferred in pol.allowed_models:
            if MODEL_IS_EXTERNAL.get(preferred, True) and not pol.allow_external:
                raise PolicyError(
                    f"{engagement}: external processing prohibited by contract"
                )
            return preferred
        for candidate in pol.allowed_models:
            if not MODEL_IS_EXTERNAL.get(candidate, True) or pol.allow_external:
                return candidate
        raise PolicyError(f"{engagement}: no permitted model available")

    def _day_key(self, engagement: str) -> tuple[str, str]:
        return (engagement, time.strftime("%Y-%m-%d"))

    # -- the one entry point ---------------------------------------------
    def call(
        self,
        *,
        prompt: str,
        user: str,
        team: str,
        engagement: str,
        capability: str,
        invoke: Callable[[str, str], tuple[str, int, int]],
        preferred_model: str = "frontier-large",
    ) -> tuple[str, AuditRecord]:
        """Route, redact, invoke, meter, log.

        `invoke(model, prompt) -> (text, in_tokens, out_tokens)` is the only
        thing the gateway does not own, which keeps it testable offline.
        """
        rid = uuid.uuid4().hex[:12]
        pol = self.policy_for(engagement)

        spent = self._spend[self._day_key(engagement)]
        if spent >= pol.max_usd_per_day:
            rec = self._record(
                rid, user, team, engagement, preferred_model, capability,
                0, 0, 0.0, 0, blocked=True, reason="daily budget exhausted",
            )
            raise PolicyError(f"{engagement}: daily budget exhausted ({spent:.2f} USD)")

        model = self.select_model(engagement, preferred_model)

        red = redact(prompt) if pol.redact else RedactionResult(prompt)
        text, tin, tout = invoke(model, red.text)

        cin, cout = PRICING_USD_PER_MTOK.get(model, (0.0, 0.0))
        usd = (tin / 1e6) * cin + (tout / 1e6) * cout
        self._spend[self._day_key(engagement)] += usd

        rec = self._record(
            rid, user, team, engagement, model, capability,
            tin, tout, usd, len(red.findings),
        )
        return text, rec

    def _record(self, rid, user, team, engagement, model, capability,
                tin, tout, usd, redactions, blocked=False, reason=None) -> AuditRecord:
        rec = AuditRecord(
            request_id=rid, ts=time.time(), user=user, team=team,
            engagement=engagement, model=model, capability=capability,
            input_tokens=tin, output_tokens=tout, usd=usd,
            redactions=redactions, blocked=blocked, reason=reason,
        )
        self.records.append(rec)
        if self.audit_path:
            with self.audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(rec)) + "\n")
        return rec

    # -- reporting -------------------------------------------------------
    def cost_by(self, key: str = "team") -> dict[str, float]:
        out: dict[str, float] = defaultdict(float)
        for r in self.records:
            out[getattr(r, key)] += r.usd
        return dict(out)

    def summary(self) -> dict[str, Any]:
        return {
            "requests": len(self.records),
            "blocked": sum(r.blocked for r in self.records),
            "total_usd": round(sum(r.usd for r in self.records), 4),
            "redactions": sum(r.redactions for r in self.records),
            "by_team": {k: round(v, 4) for k, v in self.cost_by("team").items()},
            "by_engagement": {
                k: round(v, 4) for k, v in self.cost_by("engagement").items()
            },
        }
