"""Base contracts for future planned Dahlia reconstruction engine nodes (non-breaking bland stubs)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class NodeExecutionResult:
    stage_id: str
    status: str  # "NOT_IMPLEMENTED_STUB" | "COMPLETED" | "BLOCKED_HUMAN_GATE" | "FAILED"
    ok: bool = True
    safe_noop: bool = True
    message: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)
    recovery_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FutureStubNode:
    """Base class for planned neural/asset/verification engines from dahlia_report.txt."""

    stage_id: str = ""
    title: str = ""
    planned_engine: str = ""
    planned_inputs: tuple[str, ...] = ()
    planned_outputs: tuple[str, ...] = ()

    def validate_inputs(self, inputs: dict[str, Any]) -> list[str]:
        return [k for k in self.planned_inputs if k not in inputs]

    def run(self, inputs: dict[str, Any] | None = None) -> NodeExecutionResult:
        payload = dict(inputs or {})
        return NodeExecutionResult(
            stage_id=self.stage_id,
            status="NOT_IMPLEMENTED_STUB",
            ok=True,
            safe_noop=True,
            message=(
                f"[{self.stage_id}] '{self.title}' is a planned stub node ({self.planned_engine}). "
                f"Inputs={list(self.planned_inputs)}, ExpectedOutputs={list(self.planned_outputs)}."
            ),
            outputs={"received_keys": sorted(payload.keys())},
        )
