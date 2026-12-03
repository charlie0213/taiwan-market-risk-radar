"""Alex 多代理狀態機與預算熔斷器（可復用核心引擎）。

提供：
1. 任務 DAG 排程（強制限制同時最多 N 個子代理，預設 3，禁止遞迴）。
2. BudgetGuard：以步數、呼叫次數與可選 Token/費用上限實作熔斷與降級提示。
3. 斷點存檔與續傳（JSON Checkpoint），確保中斷或更換平台不重頭開始。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set


class BudgetExceededError(RuntimeError):
    """超過任務步數、呼叫次數或 Token 預算時觸發。"""


class GuardrailViolationError(RuntimeError):
    """違反併發數或遞迴深度限制時觸發。"""


@dataclass
class BudgetGuard:
    max_calls: int = 20
    max_tokens: Optional[int] = None
    max_concurrent_subagents: int = 3
    max_recursion_depth: int = 1
    calls_used: int = 0
    tokens_used: int = 0
    history: List[Dict[str, object]] = field(default_factory=list)

    def check_before_call(self, role_id: str, depth: int = 1, est_tokens: int = 0) -> None:
        if depth > self.max_recursion_depth:
            raise GuardrailViolationError(
                f"拒絕啟動 {role_id}：遞迴深度 {depth} 超過上限 {self.max_recursion_depth}"
            )
        if self.calls_used + 1 > self.max_calls:
            raise BudgetExceededError(
                f"已達呼叫上限 ({self.max_calls})，停止執行 {role_id} 並保存進度。"
            )
        if self.max_tokens is not None and (self.tokens_used + est_tokens > self.max_tokens):
            raise BudgetExceededError(
                f"預估 Token ({self.tokens_used + est_tokens}) 超過上限 ({self.max_tokens})。"
            )

    def record(self, role_id: str, tokens: int = 0, status: str = "ok") -> None:
        self.calls_used += 1
        self.tokens_used += max(0, int(tokens))
        self.history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "role_id": role_id,
                "tokens": tokens,
                "status": status,
            }
        )


@dataclass
class AgentTask:
    task_id: str
    role_id: str
    description: str
    depends_on: List[str] = field(default_factory=list)
    tier: str = "mid"
    max_retries: int = 2
    status: str = "pending"  # pending | running | completed | failed | blocked
    retries: int = 0
    output_path: Optional[str] = None
    summary: str = ""


class AlexOrchestrator:
    """輕量、可測試、支援斷點續傳的任務協調器。"""

    def __init__(self, checkpoint_path: Path, budget: Optional[BudgetGuard] = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.budget = budget or BudgetGuard()
        self.tasks: Dict[str, AgentTask] = {}

    def add_task(self, task: AgentTask) -> None:
        self.tasks[task.task_id] = task

    def ready_batch(self) -> List[AgentTask]:
        """選出所有依賴皆已完成且不超過併發上限的下一批任務。"""
        completed: Set[str] = {
            tid for tid, t in self.tasks.items() if t.status == "completed"
        }
        ready = [
            t
            for t in self.tasks.values()
            if t.status == "pending" and all(dep in completed for dep in t.depends_on)
        ]
        return ready[: self.budget.max_concurrent_subagents]

    def run_next_batch(
        self, executor: Callable[[AgentTask], Dict[str, object]]
    ) -> List[AgentTask]:
        batch = self.ready_batch()
        if len(batch) > self.budget.max_concurrent_subagents:
            raise GuardrailViolationError("單批併發數量超過上限")

        executed: List[AgentTask] = []
        for task in batch:
            self.budget.check_before_call(task.role_id, depth=1)
            task.status = "running"
            try:
                res = executor(task)
                task.summary = str(res.get("summary", ""))
                task.output_path = res.get("output_path")
                task.status = "completed"
                self.budget.record(task.role_id, tokens=int(res.get("tokens", 0)), status="ok")
            except Exception as exc:  # noqa: BLE001
                task.retries += 1
                self.budget.record(task.role_id, tokens=0, status=f"error:{exc}")
                task.status = "failed" if task.retries > task.max_retries else "pending"
            executed.append(task)
            self.save_checkpoint()
        return executed

    def save_checkpoint(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "budget": asdict(self.budget),
            "tasks": {tid: asdict(t) for tid, t in self.tasks.items()},
        }
        self.checkpoint_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load_checkpoint(cls, checkpoint_path: Path) -> "AlexOrchestrator":
        raw = json.loads(Path(checkpoint_path).read_text(encoding="utf-8"))
        budget = BudgetGuard(**raw["budget"])
        orch = cls(checkpoint_path=Path(checkpoint_path), budget=budget)
        for tid, tdata in raw["tasks"].items():
            orch.tasks[tid] = AgentTask(**tdata)
        return orch
