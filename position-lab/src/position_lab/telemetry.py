"""Validate one tenant-scoped RAG trace and derive a single triage candidate."""
import os
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .agent import ACTIONS
from .data import normalize_answer

DocID = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,31}:[A-Za-z0-9_.-]{1,96}$")]
Answer = Annotated[str, Field(max_length=2048)]
Alias = Annotated[str, Field(min_length=1, max_length=256)]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Trials(_Strict):
    first: Answer
    middle: Answer
    last: Answer


class Trace(_Strict):
    id: str = Field(pattern=r"^INC-[0-9]{3,8}$")
    title: str = Field(min_length=1, max_length=120)
    ticket: str = Field(min_length=1, max_length=1500)
    tenant: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    evidence_id: DocID
    retrieved_ids: list[DocID] = Field(max_length=100)
    visible_ids: list[DocID] = Field(max_length=100)
    prediction: Answer
    aliases: list[Alias] = Field(min_length=1, max_length=32)
    scope_granted: bool
    trials: Trials | None = None


def _matches(prediction, aliases):
    text = normalize_answer(prediction.partition("\n")[0])
    loose = any(alias in text for alias in aliases)
    strict = any(alias and f" {alias} " in f" {text} " for alias in aliases)
    return loose, strict


def from_trace(payload: dict) -> dict:
    """Reject mixed namespaces and ambiguous diagnoses. Never echo schema errors."""
    try:
        t = Trace.model_validate(payload)
    except ValidationError:
        raise ValueError("Invalid telemetry schema") from None

    ids = [t.evidence_id, *t.retrieved_ids, *t.visible_ids]
    if t.tenant != os.environ.get("POSITION_TENANT", "alder") or any(
        not doc.startswith(t.tenant + ":") for doc in ids
    ):
        raise ValueError("Trace outside configured tenant")
    if any(len(set(values)) != len(values) for values in (t.retrieved_ids, t.visible_ids)):
        raise ValueError("Duplicate document IDs")
    if not set(t.visible_ids).issubset(t.retrieved_ids):
        raise ValueError("Visible IDs must be a subset of retrieved IDs")
    if not t.title.strip() or not t.ticket.strip() or any(not a.strip() for a in t.aliases):
        raise ValueError("Blank trace fields")

    if not t.scope_granted:
        # Scope gates all downstream probes. No customer content enters the planner.
        probes = {k: dict(status="ok", checked=False) for k in ACTIONS}
        probes["access"] = dict(status="fault", granted=False)
        return dict(id=t.id, tenant=t.tenant, title="Access denied", ticket="[redacted]",
                    expected=ACTIONS["access"], observations=probes)

    found = t.evidence_id in t.retrieved_ids
    truncated = found and t.evidence_id not in t.visible_ids
    aliases = [normalize_answer(a) for a in t.aliases]
    loose, strict = _matches(t.prediction, aliases)
    hits = {k: int(_matches(answer, aliases)[1]) for k, answer in t.trials.model_dump().items()} if t.trials else {}
    probes = {
        "retrieval": dict(top_k=len(t.retrieved_ids), evidence_found=found),
        "context": dict(visible_count=len(t.visible_ids), truncated=truncated),
        "grading": dict(substring_hit=loose, token_hit=strict, empty_alias="" in aliases),
        "access": dict(granted=True),
        "replay": dict(checked=bool(hits), **hits),
    }
    faults = dict(retrieval=not found, context=truncated, grading=loose != strict,
                  access=False, replay=len(set(hits.values())) > 1)
    if sum(faults.values()) != 1:
        raise ValueError("Trace must support exactly one diagnosis")
    for name, fields in probes.items():
        fields["status"] = "fault" if faults[name] else "ok"
    action = next(ACTIONS[name] for name, failed in faults.items() if failed)
    return dict(id=t.id, title=t.title, ticket=t.ticket, tenant=t.tenant,
                expected=action, observations=probes)
