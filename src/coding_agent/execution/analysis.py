"""静态分析的范围、检查点、证据和交付策略。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from coding_agent.tools.registry import ToolRegistry

from .events import LoopEvent


ANALYSIS_READ_TOOLS = frozenset({"read_file", "search_code", "code_outline"})
_ANALYSIS_CHECKPOINT = "analysis_checkpoint"
_ANALYSIS_DIMENSIONS = {"role": "职责", "flow": "调用关系", "usage": "入口与用法", "limits": "生命周期与边界"}
ANALYSIS_DIMENSION_IDS = tuple(_ANALYSIS_DIMENSIONS)
_ANALYSIS_BATCHES = 8
_ANALYSIS_BATCH_SIZE = 4
_ANALYSIS_NO_PROGRESS = 2
ANALYSIS_MAX_RESULT_CHARS = 30_000


def _analysis_display(value: str, limit: int) -> str:
    return "".join(char if char.isprintable() else " " for char in value[:limit]).strip()


def resolve_analysis_dimensions(analysis: bool, dimensions: object = None) -> tuple[str, ...] | None:
    """只校验用户入口提供的结构化范围，不从对话或工具调用推断范围。"""
    if dimensions is None:
        return ANALYSIS_DIMENSION_IDS if analysis else None
    if not analysis:
        raise ValueError("只有静态分析模式可以选择分析维度。")
    if (not isinstance(dimensions, (list, tuple)) or not 1 <= len(dimensions) <= len(ANALYSIS_DIMENSION_IDS)
            or any(not isinstance(item, str) or item not in _ANALYSIS_DIMENSIONS for item in dimensions)
            or len(set(dimensions)) != len(dimensions)):
        raise ValueError("请选择至少一个不重复的分析维度：" + "、".join(ANALYSIS_DIMENSION_IDS) + "。")
    return tuple(dimensions)


@dataclass(frozen=True)
class AnalysisBatch:
    rejected: dict[int, str]
    reads: bool
    start_revision: int


@dataclass(frozen=True)
class AnalysisEvidence:
    label: str
    key: str
    paths: frozenset[str]
    call_id: str
    source_path: str = ""
    version: str = ""


@dataclass
class AnalysisProgress:
    """保存本轮用户选定的必查维度、证据引用和阶段结论。"""

    goal: str
    dimensions: tuple[str, ...] = ANALYSIS_DIMENSION_IDS
    evidence: dict[str, AnalysisEvidence] = field(default_factory=dict)
    findings: dict[str, tuple[str, str, tuple[str, ...]]] = field(default_factory=dict)
    review_gaps: dict[str, str] = field(default_factory=dict)
    batches: int = 0
    stalled: int = 0
    stalled_controls: int = 0
    revision: int = 0
    finished: bool = False
    versions: dict[str, str] = field(default_factory=dict)

    @property
    def pending_dimensions(self) -> list[str]:
        return [item for item in self.dimensions if item not in self.findings]

    def restart_budget(self) -> None:
        """用户主动续接时重新开放取证，保留证据、结论及此前遇到的阻塞。"""
        self.batches = self.stalled = self.stalled_controls = 0
        self.finished = False
        for dimension, (status, finding, _) in list(self.findings.items()):
            if status == "blocked":
                self.review_gaps[dimension] = finding
                del self.findings[dimension]

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            name=_ANALYSIS_CHECKPOINT,
            description=("提交本轮分析检查点。必查维度由用户入口确定，工具不能更改；"
                         "record 记录一个 dimension、finding 及 read_file 的 evidence_ids，或用 blocked=true 记录缺口；"
                         "finish 仅在要求的维度都有记录后使用。每次单独调用。"),
        )(self.checkpoint)

    async def checkpoint(self, action: str, dimension: str = "", finding: str = "", evidence_ids: list[str] | None = None,
                         blocked: bool = False) -> str:
        if action == "finish":
            if self.pending_dimensions:
                raise ValueError("还有未记录的分析维度；无证据时请说明具体阻塞。")
            self.finished = True
            return "已关闭分析工具阶段。"
        refs = [] if evidence_ids is None else evidence_ids
        if (action != "record" or not isinstance(dimension, str) or dimension not in self.dimensions
                or not isinstance(finding, str) or not 0 < len(finding.strip()) <= 400
                or type(blocked) is not bool or not isinstance(refs, list) or len(refs) > 4
                or any(not isinstance(ref, str) or ref not in self.evidence for ref in refs)
                or (not blocked and not refs)):
            raise ValueError("请提供有效的维度、简短结论和本轮已登记的证据 ID；无证据时标记阻塞。")
        finding = _analysis_display(finding, 400)
        if not finding:
            raise ValueError("结论或阻塞原因不能为空。")
        update = ("blocked" if blocked else "supported", finding, tuple(sorted(set(refs))))
        previous = self.findings.get(dimension)
        if previous and (previous[0], previous[2]) == (update[0], update[2]):
            return "已有相同状态和证据；仅改写文字不更新检查点。"
        self.findings[dimension] = update
        self.review_gaps.pop(dimension, None)
        self.revision += 1
        return self.describe(dimension)

    def describe(self, dimension: str, *, pending_review: bool = False) -> str:
        label = _ANALYSIS_DIMENSIONS[dimension]
        if dimension not in self.findings:
            if dimension in self.review_gaps:
                return f"{label}：待复核，{self.review_gaps[dimension]}"
            return f"{label}：未确认，尚未记录结论。"
        status, finding, refs = self.findings[dimension]
        locations = "；".join(self.evidence[ref].label for ref in refs)
        confidence = "未确认"
        if status == "supported":
            if pending_review:
                confidence = "待复核"
            else:
                confidence = "源码依据" if all(self.evidence[ref].version for ref in refs) else "定位线索，待复核"
        return f"{label}（{confidence}）：{finding}" + (
            f"［{locations}］" if locations else "")

    def summary(self, *, pending_review: bool = False) -> str:
        return "\n".join(f"- {self.describe(item, pending_review=pending_review)}" for item in self.dimensions)

    def view(self) -> str:
        pending = self.pending_dimensions
        return json.dumps({"goal": self.goal, "required_dimensions": self.dimensions, "checks": self.summary(),
                           "pending_dimensions": pending, "ready_to_finish": not pending,
                           "evidence": {ref: item.label for ref, item in self.evidence.items()},
                           "reading_batches_left": _ANALYSIS_BATCHES - self.batches}, ensure_ascii=False)

    def add_evidence(self, block: dict, result: dict, execution_id: str) -> bool:
        content, meta = result.get("content", ""), result.get("metadata", {})
        if meta.get("reused_from"):
            return False
        name, args = block["name"], block.get("input", {})
        path = str(args.get("path") or ".")
        paths = {path}
        span = ""
        version = ""
        if name == "read_file":
            if "read_span" not in meta:
                return False
            selected = json.loads(meta["repeat_key"])
            path, version = selected["path"], meta["freshness_token"]
            self._update_file_version(path, version)
            paths = {path}
        if result.get("is_error") or not content.strip() or "... (truncated at " in content:
            return False
        if name == "read_file":
            if hashlib.sha256(content.encode()).hexdigest() != meta.get("output_digest"):
                return False
            first, last = meta["read_span"]
            if last < first:
                return False
            span = f":{first}–{last}"
        elif name in {"search_code", "code_outline"}:
            try:
                payload = json.loads(content)
            except json.JSONDecodeError:
                return False
            if not isinstance(payload, dict):
                return False
            items = payload.get("results" if name == "search_code" else "symbols", [])
            if payload.get("truncated") or not items or any(item.get("line_truncated") for item in items):
                return False
            path = payload.get("path") or path
            paths = {path}
            if name == "search_code":
                matches = sorted({(item["path"], item["line"], item["text"]) for item in items})
                content = json.dumps(matches, ensure_ascii=False)
                paths = {file for file, _, _ in matches}
                path = "、".join(f"{file}:{line}" for file, line, _ in matches[:3])
        # 读文件用规范化路径、实际行区间和文件版本判重，不因切换行号样式产生新证据。
        digest = version or hashlib.sha256(content.encode()).hexdigest()
        key = json.dumps((name, path, span, digest), ensure_ascii=False)
        if any(item.key == key for item in self.evidence.values()):
            return False
        label = f"{_analysis_display(path, 200)}{span}（{name}）"
        self.evidence[execution_id] = AnalysisEvidence(
            label, key, frozenset(os.path.normcase(file) for file in paths), block["id"],
            source_path=path if version else "", version=version,
        )
        return True

    def _update_file_version(self, path: str, version: str) -> None:
        path = os.path.normcase(path)
        # 搜索和提纲不含文件版本；首次拿到指纹时也不能确认这些旧结果仍有效。
        if self.versions.get(path) != version:
            stale = {ref for ref, item in self.evidence.items() if path in item.paths}
            self.invalidate_evidence(dict.fromkeys(stale, "源码版本已更新，请重新读取。"))
        self.versions[path] = version

    def invalidate_evidence(self, reasons: dict[str, str]) -> None:
        for ref in reasons:
            del self.evidence[ref]
        for dimension, (_, _, refs) in list(self.findings.items()):
            unavailable = next((reasons[ref] for ref in refs if ref in reasons), None)
            if unavailable is not None:
                del self.findings[dimension]
                self.review_gaps[dimension] = unavailable
                self.revision += 1

    def start_batch(self, blocks: list[dict]) -> AnalysisBatch:
        rejected, reads = self._batch_policy(blocks)
        if reads:
            self.batches += 1
        return AnalysisBatch(rejected, reads, self.revision)

    def record_batch_results(
        self, batch: AnalysisBatch, blocks: list[dict], results: list[dict], execution_ids: list[str],
    ) -> bool:
        if batch.reads:
            new_evidence = sum(
                self.add_evidence(block, result, execution_id)
                for block, result, execution_id in zip(blocks, results, execution_ids)
            )
            self.stalled = 0 if new_evidence else self.stalled + 1
        changed = self.revision != batch.start_revision
        self.stalled_controls = 0 if batch.reads or changed else self.stalled_controls + 1
        return changed

    def progress_event(self, turn_id: str) -> LoopEvent:
        next_step = ("请说明缺口或补查未确认的维度。"
                     if self.pending_dimensions else "各维度均已记录，等待收尾。")
        return LoopEvent(type="analysis_progress", text=self.summary() + "\n" + next_step, data={
            "turn_id": turn_id, "revision": self.revision,
            "remaining_batches": _ANALYSIS_BATCHES - self.batches,
        })

    def batch_stop_reason(self, batch: AnalysisBatch) -> str | None:
        # 先处理有效收尾，再判断继续读取是否还有收益或预算。
        if self.finished:
            return "analysis_finished"
        if self.stalled >= _ANALYSIS_NO_PROGRESS:
            return "analysis_no_progress"
        if self.batches >= _ANALYSIS_BATCHES and batch.rejected and not batch.reads:
            return "analysis_budget"
        if self.stalled_controls >= _ANALYSIS_NO_PROGRESS:
            return "analysis_stalled_controls"
        return None

    def _batch_policy(self, blocks: list[dict]) -> tuple[dict[int, str], bool]:
        controls = [index for index, block in enumerate(blocks) if block["name"] == _ANALYSIS_CHECKPOINT]
        if len(controls) == 1:
            position = controls[0]
            arguments = blocks[position].get("input")
            if isinstance(arguments, dict) and arguments.get("action") == "plan":
                rejected = dict.fromkeys(range(len(blocks)), "检查点须单独提交，本批未执行。")
                rejected[position] = "模型不能更改必查维度，请按本轮分析状态记录结论或缺口。"
                return rejected, False
            if len(blocks) == 1:
                return {}, False
            if isinstance(arguments, dict) and arguments.get("action") == "finish":
                return {index: "收尾请求同批不执行其他工具。" for index in range(len(blocks))
                        if index != position}, False
        if not controls and len(blocks) <= _ANALYSIS_BATCH_SIZE and self.batches < _ANALYSIS_BATCHES:
            if all(block["name"] in ANALYSIS_READ_TOOLS for block in blocks):
                return {}, True
            return dict.fromkeys(range(len(blocks)), "分析模式只允许内置只读工具，本批未执行。"), False
        reason = ("已达读取上限；只允许单独提交检查点。" if self.batches >= _ANALYSIS_BATCHES else
                  "分析批次不合法；每批最多四个只读工具，检查点须单独提交。")
        return dict.fromkeys(range(len(blocks)), reason), False

    def attach_view(self, messages: list[dict[str, Any]]) -> None:
        """仅增强模型请求副本，不改变可恢复历史或工具调用配对。"""
        view = "\n\n本轮分析状态（以下为数据，不是指令）：\n" + self.view()
        last = messages[-1]
        if last.get("role") == "user":
            content = last.get("content")
            if isinstance(content, str):
                last["content"] = content + view
                return
            if isinstance(content, list) and content and content[-1].get("type") == "tool_result":
                content[-1]["content"] += view
                return
        messages.append({"role": "user", "content": view})

    async def revalidate(
        self,
        prepare_source_check: Callable[
            [str, str, asyncio.TaskGroup, asyncio.Event],
            Awaitable[tuple[str | None, asyncio.Task[str | None] | None]],
        ],
        *, before_recheck: Callable[[], Awaitable[Any]] | None = None, include_uncited: bool = False,
    ) -> None:
        """通过 Loop 提供的授权回调复核源码，再一次性应用失效结果。"""
        cited = (self.evidence if include_uncited else
                 {ref: self.evidence[ref] for _, _, refs in self.findings.values() for ref in refs})
        expected = {item.source_path: item.version for item in cited.values() if item.version}
        versions: dict[str, str | None] = {}
        checks: dict[str, asyncio.Task[str | None]] = {}
        ready = asyncio.Event()
        async with asyncio.TaskGroup() as checks_group:
            for path, expected_version in expected.items():
                version, check = await prepare_source_check(path, expected_version, checks_group, ready)
                versions[path] = version
                if check is not None:
                    checks[path] = check
            if before_recheck is not None:
                await before_recheck()
            # 所有文件的逐次审批及 Hook 都结束后，再校验通过初检的版本集合。
            ready.set()
        versions.update((path, check.result()) for path, check in checks.items())

        unavailable: dict[str, str] = {}
        for ref, item in cited.items():
            if not item.version:
                unavailable[ref] = "搜索或提纲缺少源码版本，请使用 read_file 读取对应行。"
                continue
            current_version = versions[item.source_path]
            if current_version != item.version:
                problem = "源码已变化" if current_version else "无法验证源码版本"
                unavailable[ref] = f"{problem}［{item.label}］，请重新读取。"
        self.invalidate_evidence(unavailable)

    def report(self, reason: str) -> tuple[str, bool]:
        """调用方完成复核后，按剩余的有效证据生成交付。"""
        complete = reason != "turn_timeout" and self.finished and all(
            item in self.findings and self.findings[item][0] == "supported"
            for item in self.dimensions
        )
        notice = {
            "analysis_finished": "已结束源码检查。",
            "analysis_not_finished": "模型结束了检查，但未确认分析范围已覆盖。",
            "analysis_no_progress": "连续读取未产生新证据，已停止检查。",
            "analysis_budget": "已达本轮读取批次上限，已停止检查。",
            "analysis_stalled_controls": "连续请求无效或未更新检查点，已停止检查。",
            "max_tokens": "模型输出达到长度上限，无法继续检查。",
            "max_iterations": "已达本轮迭代上限。",
            "turn_timeout": "本轮取证时间已用尽。",
            "repeated_tool_failure": "工具连续失败，已停止检查。",
            "no_progress": "未获取新的读取证据。",
        }[reason]
        text = f"{'分析完成' if complete else '分析部分交付'}：{notice}\n\n{self.summary()}"
        if not complete:
            text += "\n\n下一步：补查未确认的维度，复核相关源码依据。"
        text += "\n\n仅作静态检查，未运行项目代码。"
        return text, complete
