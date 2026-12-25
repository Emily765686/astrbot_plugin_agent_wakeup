"""Dynamic wake scheduling for the bot's existing native private-chat agent.

The plugin owns timers and delivery gating only. Every wake is a native
``Context.agent.run_turn`` in the selected existing conversation, using the
configured main runtime, persona, memory, history and tools. It never creates
a provider, a prompt-completion call, a temporary conversation or a persona.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, StarTools
from astrbot.api.web import error_response, json_response, request
from astrbot.core.agent.output import PlainOutput
from astrbot.core.agent_output_content import chain_from_content
from astrbot.core.platform.message_type import MessageType
from astrbot.core.agent.input import PlainInput

PLUGIN_NAME = "astrbot_plugin_agent_wakeup"
API_ROOT = f"/{PLUGIN_NAME}"
SILENT_MARKER = "[AGENT_SILENT]"
INTERNAL_TAG = "【主动陪伴检查｜内部调度说明】"
ACTIVE_JOB_STATES = {"queued", "running", "sending"}
FINAL_JOB_STATES = {"sent", "silent", "cancelled", "failed"}

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": False,
    "min_silence_minutes": 30.0,
    "max_silence_minutes": 90.0,
    "daily_limit": 6,
    "daily_wake_limit": 12,
    "quiet_start": "23:00",
    "quiet_end": "08:00",
    "whitelist": [],
    "timezone": "Asia/Shanghai",
}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write one complete JSON snapshot and atomically replace its target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        # Durability matters for timer ownership and daily delivery accounting.
        import os

        os.fsync(handle.fileno())
    temporary.replace(path)


class AgentWakeupPlugin(Star):
    """Schedule native main-agent turns without authoring any of their replies."""

    def __init__(self, context: Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.config = config if config is not None else AstrBotConfig()
        self.data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        self.state_path = self.data_dir / "wake_state.json"
        self._needs_wake_counter_migration = False
        self.state = self._load_state()
        self.cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
        self._config_lock = asyncio.Lock()
        self._lock = asyncio.Lock()
        self._generation: dict[str, int] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._active: dict[str, dict[str, Any]] = {}
        self._cancel_tasks: set[asyncio.Task[Any]] = set()
        self._scheduler_task: asyncio.Task[Any] | None = None
        self._scheduler_event = asyncio.Event()
        self._started = False
        self._stopping = False
        self._register_web_apis()

    # ------------------------------------------------------------------
    # State and configuration
    # ------------------------------------------------------------------
    def _load_state(self) -> dict[str, Any]:
        """Load persistent scheduler state; preserve a corrupt file for diagnosis."""
        empty = {
            "version": 2,
            "daily_date": "",
            "daily_sent": 0,
            "daily_wakes": 0,
            "last_proactive_at": None,
            "last_decision": None,
            "chats": {},
            "jobs": {},
            "storage_error": None,
        }
        if not self.state_path.exists():
            self._needs_wake_counter_migration = True
            return empty
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("state root is not an object")
            self._needs_wake_counter_migration = "daily_wakes" not in loaded
            state = {**empty, **loaded}
            if not isinstance(state.get("chats"), dict):
                state["chats"] = {}
            if not isinstance(state.get("jobs"), dict):
                state["jobs"] = {}
            return state
        except Exception as exc:
            logger.error("[agent_wakeup] Invalid state file: %s", exc)
            try:
                backup = self.state_path.with_name(
                    f"wake_state.corrupt.{int(time.time())}.json"
                )
                backup.write_bytes(self.state_path.read_bytes())
                empty["storage_error"] = f"状态文件损坏，已保留副本 {backup.name}"
            except Exception:
                logger.exception("[agent_wakeup] Could not preserve invalid state file")
            self._needs_wake_counter_migration = True
            return empty

    async def _persist_locked(self) -> bool:
        """Persist state while the caller owns ``self._lock``."""
        try:
            self.state["updated_at"] = time.time()
            await asyncio.to_thread(_write_json_atomic, self.state_path, self.state)
            self.state["storage_error"] = None
            return True
        except Exception as exc:
            logger.exception("[agent_wakeup] State persistence failed")
            self.state["storage_error"] = f"{type(exc).__name__}: {exc}"
            return False

    def _tz(self, cfg: dict[str, Any] | None = None) -> ZoneInfo:
        return ZoneInfo(str((cfg or self.cfg).get("timezone", "Asia/Shanghai")))

    @staticmethod
    def _clock_label(timestamp: float | None, tz: ZoneInfo) -> str:
        if timestamp is None:
            return "尚无"
        return datetime.fromtimestamp(float(timestamp), tz).strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _parse_hhmm(value: str) -> tuple[int, int]:
        match = re.fullmatch(r"(\d{2}):(\d{2})", value)
        if not match:
            raise ValueError("免打扰时间须为 HH:MM，例如 23:00")
        hour, minute = map(int, match.groups())
        if hour > 23 or minute > 59:
            raise ValueError("免打扰时间超出范围")
        return hour, minute

    def _platform_ids(self) -> list[str]:
        """Return configured platform instance ids without creating an adapter."""
        try:
            manager = self.context.platform_manager
            getter = getattr(manager, "get_insts", None)
            instances = getter() if callable(getter) else getattr(manager, "platform_insts", [])
            ids: list[str] = []
            for platform in instances:
                meta = platform.meta()
                platform_id = str(getattr(meta, "id", "") or "")
                name = str(getattr(meta, "name", "") or "")
                if platform_id:
                    ids.append((platform_id, name))  # type: ignore[arg-type]
            return ids  # type: ignore[return-value]
        except Exception as exc:
            logger.debug("[agent_wakeup] Platform list unavailable: %s", exc)
            return []

    def _normalize_config(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Validate all inputs before they reach either config or runtime state."""
        tz_name = str(raw.get("timezone", DEFAULT_CONFIG["timezone"]) or "").strip()
        try:
            ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("时区名称无效") from None

        def number(key: str, default: float, *, integer: bool = False) -> float | int:
            value = raw.get(key, default)
            if isinstance(value, bool):
                raise ValueError(f"{key} 须为数字")
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key} 须为数字") from None
            if parsed != parsed or parsed in (float("inf"), float("-inf")):
                raise ValueError(f"{key} 须为有限数字")
            if integer:
                if parsed != int(parsed):
                    raise ValueError(f"{key} 须为整数")
                return int(parsed)
            return parsed

        minimum = float(number("min_silence_minutes", 30.0))
        maximum = float(number("max_silence_minutes", 90.0))
        if minimum < 0.05 or minimum > 10080:
            raise ValueError("最短沉默须在 0.05 到 10080 分钟之间")
        if maximum < 0.05 or maximum > 10080:
            raise ValueError("最长沉默须在 0.05 到 10080 分钟之间")
        if minimum > maximum:
            raise ValueError("最短沉默须不大于最长沉默")
        daily = int(number("daily_limit", 6, integer=True))
        if not 1 <= daily <= 100:
            raise ValueError("每日上限须为 1 到 100 的整数")
        daily_wakes = int(number("daily_wake_limit", 12, integer=True))
        if not 1 <= daily_wakes <= 100:
            raise ValueError("每日唤醒上限须为 1 到 100 的整数")

        start = str(raw.get("quiet_start", "") or "").strip()
        end = str(raw.get("quiet_end", "") or "").strip()
        if bool(start) != bool(end):
            raise ValueError("免打扰开始和结束须同时填写，或同时留空")
        if start:
            self._parse_hhmm(start)
            self._parse_hhmm(end)

        raw_whitelist = raw.get("whitelist", [])
        if isinstance(raw_whitelist, str):
            raw_items = [part.strip() for part in re.split(r"[\n,，]+", raw_whitelist)]
        elif isinstance(raw_whitelist, list):
            raw_items = [str(part).strip() for part in raw_whitelist]
        else:
            raise ValueError("白名单须为会话列表")
        platform_ids = self._platform_ids()
        whitelist: list[str] = []
        for item in raw_items:
            if not item:
                continue
            if item.isdigit():
                qq = [pid for pid, pname in platform_ids if pname == "aiocqhttp" or pid.startswith("qq_")]
                if len(qq) != 1:
                    raise ValueError("填写完整会话 ID（平台ID:FriendMessage:QQ号）")
                item = f"{qq[0]}:FriendMessage:{item}"
            if not re.fullmatch(r"[^:\s]+:FriendMessage:[^:\s]+", item):
                raise ValueError("白名单仅接受私聊会话 ID，例如 qq_xxx:FriendMessage:12345")
            if item not in whitelist:
                whitelist.append(item)
        return {
            "enabled": bool(raw.get("enabled", False)),
            "min_silence_minutes": minimum,
            "max_silence_minutes": maximum,
            "daily_limit": daily,
            "daily_wake_limit": daily_wakes,
            "quiet_start": start,
            "quiet_end": end,
            "whitelist": whitelist,
            "timezone": tz_name,
        }

    # ------------------------------------------------------------------
    # Lifecycle and conversation bootstrap
    # ------------------------------------------------------------------
    @filter.on_plugin_loaded()
    async def _on_plugin_loaded(self, metadata: Any) -> None:
        if getattr(metadata, "name", None) == PLUGIN_NAME and not self._started:
            await self._start()

    async def _start(self) -> None:
        self._started = True
        self._stopping = False
        # Python tasks cannot survive a process restart or module reload.
        # Settle any previously in-flight record from the durable journal so
        # that a stale "sending" entry can never block the UI or be retried
        # as if it had succeeded. The native run owns its own execution state.
        async with self._lock:
            recovered = False
            for job in self.state["jobs"].values():
                if job.get("state") not in ACTIVE_JOB_STATES:
                    continue
                was_sending = job.get("state") == "sending"
                job.update(
                    state="failed" if was_sending else "cancelled",
                    finished_at=job.get("finished_at") or time.time(),
                    detail=(
                        "插件重启或重载时投递被中断；可能未送达，未计作已发送。"
                        if was_sending
                        else "插件重启或重载时本轮尚未投递，旧任务已作废。"
                    ),
                )
                recovered = True
                self.state["last_decision"] = self._decision(job["state"], "上次唤醒被中断", job["detail"], job)
            if recovered:
                await self._persist_locked()
        try:
            self.cfg = self._normalize_config(dict(self.config))
        except Exception as exc:
            logger.exception("[agent_wakeup] Invalid startup configuration")
            self.cfg = {**DEFAULT_CONFIG}
            self.state["last_decision"] = {
                "at": time.time(),
                "action": "failed",
                "title": "配置无效，未启用调度",
                "detail": str(exc),
                "mode": "system",
            }
            async with self._lock:
                await self._persist_locked()
            return
        try:
            for umo in self.cfg["whitelist"]:
                await self._bootstrap_chat(umo, time.time())
        except Exception as exc:
            logger.exception("[agent_wakeup] Conversation bootstrap failed")
            self.state["storage_error"] = f"会话历史初始化失败：{exc}"
        async with self._lock:
            await self._rollover_daily_locked(time.time())
            now = time.time()
            if self._needs_wake_counter_migration:
                # Version 1 counted only delivered messages. Include both
                # delivered and silent decisions already made on this date.
                today = datetime.fromtimestamp(now, self._tz()).date()
                migrated = 0
                for job in self.state["jobs"].values():
                    finished = job.get("finished_at")
                    if job.get("state") in {"sent", "silent"} and finished is not None:
                        if datetime.fromtimestamp(float(finished), self._tz()).date() == today:
                            migrated += 1
                self.state["daily_wakes"] = max(
                    migrated, int(self.state.get("daily_sent", 0))
                )
                self.state["version"] = 2
                self._needs_wake_counter_migration = False
            if self.cfg["enabled"]:
                for umo in self.cfg["whitelist"]:
                    chat = self.state["chats"].get(umo)
                    if chat is not None and (chat.get("next_due_at") is not None or chat.get("resume_at") is not None):
                        continue
                    self._arm_next_round_locked(umo, now, "startup_no_timer")
            await self._persist_locked()
        self._scheduler_task = asyncio.create_task(
            self._scheduler_loop(), name="agent-wakeup-scheduler"
        )
        logger.info(
            "[agent_wakeup] ready; enabled=%s contacts=%d active_wake=%s",
            self.cfg["enabled"], len(self.cfg["whitelist"]), bool(self._active),
        )

    async def terminate(self) -> None:
        """Stop all owned work and invalidate turns before the module is unloaded."""
        self._stopping = True
        async with self._lock:
            cancels: list[Any] = []
            for umo in list(self._active):
                cancels.extend(self._abort_wake_locked(umo, "插件停用或重载，本次唤醒已作废"))
            for active in self._active.values():
                job = self.state["jobs"].get(active.get("job_id", ""))
                if job and job.get("state") == "sending":
                    job.update(state="failed", finished_at=time.time(), detail="插件停用或重载时投递被中断；结果未确认，未计作已发送。")
                    self.state["last_decision"] = self._decision("failed", "消息投递被中断", job["detail"], job)
            await self._persist_locked()
        for run in cancels:
            if run is not None:
                self._schedule_run_cancel(run)
        tasks = [task for task in self._tasks.values() if not task.done()]
        scheduler = self._scheduler_task
        if scheduler is not None and not scheduler.done():
            tasks.append(scheduler)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        cancel_tasks = list(self._cancel_tasks)
        if cancel_tasks:
            await asyncio.gather(*cancel_tasks, return_exceptions=True)
        self._tasks.clear()
        self._active.clear()
        self._scheduler_task = None
        logger.info("[agent_wakeup] terminated; all timers and wake handles cleared")

    @staticmethod
    def _event_timestamp(value: Any) -> float | None:
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, str):
            try:
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        else:
            return None
        if dt.tzinfo is None:
            # AstrBot persists these timestamps as UTC without a tz suffix.
            from datetime import timezone

            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()

    async def _bootstrap_chat(self, umo: str, now: float) -> bool:
        """Seed a newly whitelisted chat from its latest real human user event.

        This only reads existing state. A missing conversation or missing event
        store never creates a conversation; tracking starts on the next inbound
        private message from that contact.
        """
        if umo in self.state["chats"]:
            return False
        chat: dict[str, Any] = {
            "last_user_at": None,
            "round_id": None,
            "last_source": None,
            "sampled_wait_seconds": None,
            "next_due_at": None,
            "last_wake_round": None,
            "last_wake_at": None,
            "round_started_at": None,
            "resume_at": None,
            "pause_reason": None,
            "last_error": None,
        }
        try:
            cid = await self.context.conversations.get_curr_conversation_id(umo)
            if cid:
                store = self.context.conversations.db.conversation_store
                events = await store.events(
                    cid, event_type="message.appended", descending=True, limit=100
                )
                for event in events:
                    payload = event.payload if isinstance(event.payload, dict) else {}
                    message = payload.get("message")
                    if not isinstance(message, dict) or message.get("role") != "user":
                        continue
                    parts = message.get("content", [])
                    texts = [
                        str(part.get("text", ""))
                        for part in parts
                        if isinstance(part, dict) and part.get("type") == "text"
                    ] if isinstance(parts, list) else []
                    joined = "\n".join(texts).lstrip()
                    if not joined or joined.startswith("<system_reminder>"):
                        continue
                    if joined.startswith("【主动陪伴检查") or joined.startswith("【主 Agent 动态唤醒"):
                        continue
                    stamp = self._event_timestamp(getattr(event, "created_at", None))
                    if stamp is None or stamp > now + 300:
                        continue
                    wait = random.uniform(
                        self.cfg["min_silence_minutes"] * 60,
                        self.cfg["max_silence_minutes"] * 60,
                    )
                    chat.update(
                        last_user_at=stamp,
                        round_id="history-" + uuid.uuid4().hex,
                        last_source="existing_conversation_event",
                        sampled_wait_seconds=round(wait, 3),
                        next_due_at=stamp + wait,
                    )
                    break
        except Exception as exc:
            # Older conversation stores may not expose event pages. Starting
            # without a pending timer is safer than treating a bot reply as user activity.
            logger.warning("[agent_wakeup] History bootstrap unavailable for %s: %s", umo, exc)
        self.state["chats"][umo] = chat
        return True

    # ------------------------------------------------------------------
    # Quiet hours, daily accounting and scheduling
    # ------------------------------------------------------------------
    @staticmethod
    def _inside_quiet(moment: datetime, start: str, end: str) -> bool:
        if not start or not end or start == end:
            return False
        hour, minute = map(int, start.split(":"))
        current = (moment.hour, moment.minute)
        if start < end:
            return (hour, minute) <= current < tuple(map(int, end.split(":")))
        return current >= (hour, minute) or current < tuple(map(int, end.split(":")))

    def _after_quiet(self, moment: datetime, cfg: dict[str, Any]) -> datetime:
        start, end = cfg["quiet_start"], cfg["quiet_end"]
        if not start or start == end or not self._inside_quiet(moment, start, end):
            return moment
        eh, em = map(int, end.split(":"))
        end_at = moment.replace(hour=eh, minute=em, second=0, microsecond=0)
        if start > end and (moment.hour, moment.minute) >= tuple(map(int, start.split(":"))):
            end_at += timedelta(days=1)
        return end_at

    def _quiet_at(self, timestamp: float) -> bool:
        moment = datetime.fromtimestamp(timestamp, self._tz())
        return self._inside_quiet(moment, self.cfg["quiet_start"], self.cfg["quiet_end"])

    def _caps_full(self) -> bool:
        return (
            int(self.state.get("daily_sent", 0)) >= self.cfg["daily_limit"]
            or int(self.state.get("daily_wakes", 0)) >= self.cfg["daily_wake_limit"]
        )

    def _cap_reason(self) -> str | None:
        if int(self.state.get("daily_sent", 0)) >= self.cfg["daily_limit"]:
            return "daily_sent_limit"
        if int(self.state.get("daily_wakes", 0)) >= self.cfg["daily_wake_limit"]:
            return "daily_wake_limit"
        return None

    def _next_cap_recovery_at(self, now: float) -> float:
        """Return next local-day reset, moved to quiet end when it falls in quiet hours."""
        tz = self._tz()
        next_day = datetime.fromtimestamp(now, tz).date() + timedelta(days=1)
        midnight = datetime.combine(next_day, datetime.min.time(), tz)
        return self._after_quiet(midnight, self.cfg).timestamp()

    def _clear_for_restart_locked(self, chat: dict[str, Any]) -> None:
        # An abandoned candidate is discarded. A quiet-end or cap recovery
        # creates a genuinely new round, rather than firing an expired one.
        chat.update(
            round_id=None,
            next_due_at=None,
            round_started_at=None,
        )

    def _pause_for_caps_locked(self, chat: dict[str, Any], now: float) -> bool:
        reason = self._cap_reason() or "daily_wake_limit"
        resume_at = self._next_cap_recovery_at(now)
        changed = any(
            chat.get(key) != value
            for key, value in (
                ("round_id", None),
                ("next_due_at", None),
                ("round_started_at", None),
                ("resume_at", resume_at),
                ("pause_reason", reason),
            )
        )
        self._clear_for_restart_locked(chat)
        chat.update(resume_at=resume_at, pause_reason=reason)
        return changed

    def _pause_for_quiet_locked(self, chat: dict[str, Any], resume_at: float) -> bool:
        changed = any(
            chat.get(key) != value
            for key, value in (
                ("round_id", None),
                ("next_due_at", None),
                ("round_started_at", None),
                ("resume_at", resume_at),
                ("pause_reason", "quiet_hours"),
            )
        )
        self._clear_for_restart_locked(chat)
        chat.update(resume_at=resume_at, pause_reason="quiet_hours")
        return changed

    def _arm_next_round_locked(self, umo: str, now: float, source: str) -> bool:
        """Create one and only one fresh random round when no active round is retained."""
        chat = self.state["chats"].setdefault(umo, self._blank_chat())
        wait = self._sample_wait()
        chat["sampled_wait_seconds"] = round(wait, 3)
        chat["last_source"] = source
        if self._caps_full():
            self._pause_for_caps_locked(chat, now)
            return True
        if self._quiet_at(now):
            moment = self._after_quiet(datetime.fromtimestamp(now, self._tz()), self.cfg)
            self._pause_for_quiet_locked(chat, moment.timestamp())
            return True
        due = now + wait
        if self._quiet_at(due):
            moment = self._after_quiet(datetime.fromtimestamp(due, self._tz()), self.cfg)
            self._pause_for_quiet_locked(chat, moment.timestamp())
            return True
        self._clear_for_restart_locked(chat)
        chat.update(
            round_id=uuid.uuid4().hex,
            next_due_at=due,
            round_started_at=now,
            resume_at=None,
            pause_reason=None,
        )
        return True

    async def _rollover_daily_locked(self, now: float) -> bool:
        today = datetime.fromtimestamp(now, self._tz()).date().isoformat()
        if self.state.get("daily_date") != today:
            self.state["daily_date"] = today
            self.state["daily_sent"] = 0
            self.state["daily_wakes"] = 0
            return True
        return False

    def _sample_wait(self) -> float:
        return random.uniform(
            self.cfg["min_silence_minutes"] * 60, self.cfg["max_silence_minutes"] * 60
        )

    async def _scheduler_loop(self) -> None:
        try:
            while not self._stopping:
                # Clear before sampling so a message/config change arriving
                # during computation is never lost between schedule and wait.
                self._scheduler_event.clear()
                timeout = await self._schedule_due()
                if self._scheduler_event.is_set():
                    continue
                try:
                    await asyncio.wait_for(self._scheduler_event.wait(), timeout=timeout)
                except TimeoutError:
                    continue
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("[agent_wakeup] Scheduler crashed")
            self.state["storage_error"] = "调度器异常，详见日志"
            async with self._lock:
                self.state["last_decision"] = {
                    "at": time.time(),
                    "action": "failed",
                    "title": "调度器异常",
                    "detail": "调度循环已停止；重启插件可恢复，详见日志。",
                    "mode": "system",
                }
                await self._persist_locked()

    async def _schedule_due(self) -> float | None:
        async with self._lock:
            if self._stopping:
                return None
            now = time.time()
            changed = await self._rollover_daily_locked(now)
            if not self.cfg["enabled"]:
                if changed:
                    await self._persist_locked()
                return None
            delay: float | None = None
            for umo in self.cfg["whitelist"]:
                chat = self.state["chats"].get(umo)
                if not chat:
                    continue
                due_value = chat.get("next_due_at")
                if due_value is None:
                    resume_value = chat.get("resume_at")
                    if resume_value is None:
                        continue
                    resume_at = float(resume_value)
                    if resume_at > now:
                        remaining = max(0.01, resume_at - now)
                        delay = remaining if delay is None else min(delay, remaining)
                        continue
                    source = "quiet_end" if chat.get("pause_reason") == "quiet_hours" else "daily_restore"
                    self._arm_next_round_locked(umo, now, source)
                    changed = True
                    if chat.get("next_due_at") is not None:
                        remaining = max(0.01, float(chat["next_due_at"]) - now)
                    elif chat.get("resume_at") is not None:
                        remaining = max(0.01, float(chat["resume_at"]) - now)
                    else:
                        continue
                    delay = remaining if delay is None else min(delay, remaining)
                    continue
                if not chat.get("round_id") or chat.get("last_wake_round") == chat.get("round_id"):
                    continue
                if self._caps_full():
                    self._pause_for_caps_locked(chat, now)
                    changed = True
                    remaining = max(0.01, float(chat["resume_at"]) - now)
                    delay = remaining if delay is None else min(delay, remaining)
                    continue
                due = float(due_value)
                due_quiet = self._quiet_at(due)
                late_in_quiet = due <= now and self._quiet_at(now)
                if due_quiet or late_in_quiet:
                    moment = datetime.fromtimestamp(now if late_in_quiet else due, self._tz())
                    resume_at = self._after_quiet(moment, self.cfg).timestamp()
                    self._pause_for_quiet_locked(chat, resume_at)
                    changed = True
                    remaining = max(0.01, resume_at - now)
                    delay = remaining if delay is None else min(delay, remaining)
                    continue
                if due <= now:
                    task = self._tasks.get(umo)
                    if task is not None and not task.done():
                        delay = min(delay if delay is not None else 0.25, 0.25)
                        continue
                    job_id = uuid.uuid4().hex
                    self._spawn_wake_locked(umo, job_id, "auto")
                    chat["last_wake_round"] = chat["round_id"]
                    chat["next_due_at"] = None
                    changed = True
                else:
                    remaining = max(0.01, due - now)
                    delay = remaining if delay is None else min(delay, remaining)
            if changed:
                await self._persist_locked()
            return delay

    # ------------------------------------------------------------------
    # Inbound user activity and cancellation
    # ------------------------------------------------------------------
    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE, priority=10000)
    async def on_private_message(self, event: AstrMessageEvent) -> None:
        """Record only whitelisted inbound private user messages and reset the round.

        Returning ``None`` leaves the normal AstrBot main-agent pipeline intact.
        Epoch invalidation drops an in-flight generation before delivery; the
        user's new message also becomes the only pending silence round.
        """
        try:
            if event.get_message_type() != MessageType.FRIEND_MESSAGE:
                return None
            umo = event.unified_msg_origin
            if umo not in self.cfg["whitelist"]:
                return None
            sender = str(event.get_sender_id() or "")
            if sender and sender == str(event.get_self_id() or ""):
                return None
            now = time.time()
            async with self._lock:
                await self._rollover_daily_locked(now)
                chat = self.state["chats"].setdefault(umo, self._blank_chat())
                chat["last_user_at"] = now
                cancelled_runs = self._abort_wake_locked(umo, "收到你的新消息，本次唤醒已作废，重新计算沉默窗")
                self._arm_next_round_locked(umo, now, "inbound_private_message")
                await self._persist_locked()
            for run in cancelled_runs:
                if run is not None:
                    self._schedule_run_cancel(run)
            self._scheduler_event.set()
            logger.info(
                "[agent_wakeup] user activity reset for %s; next due in %.2fs",
                umo, float(chat.get("sampled_wait_seconds") or 0),
            )
        except Exception:
            logger.exception("[agent_wakeup] Failed to process inbound activity")
        return None

    @staticmethod
    def _blank_chat() -> dict[str, Any]:
        return {
            "last_user_at": None,
            "round_id": None,
            "last_source": None,
            "sampled_wait_seconds": None,
            "next_due_at": None,
            "last_wake_round": None,
            "last_wake_at": None,
            "round_started_at": None,
            "resume_at": None,
            "pause_reason": None,
            "last_error": None,
        }

    def _next_generation(self, umo: str) -> int:
        value = self._generation.get(umo, 0) + 1
        self._generation[umo] = value
        return value

    def _abort_wake_locked(self, umo: str, reason: str) -> list[Any]:
        """Invalidate one in-flight generation; a transport already awaited is not clawed back."""
        self._next_generation(umo)
        active = self._active.get(umo)
        if not active:
            return []
        job = self.state["jobs"].get(active["job_id"])
        if job and job.get("state") == "sending":
            # The adapter call has already been committed. Let it report its
            # real success/failure and account for a delivered message honestly.
            return []
        self._active.pop(umo, None)
        if job and job.get("state") in ACTIVE_JOB_STATES:
            job.update(state="cancelled", finished_at=time.time(), detail=reason)
            self.state["last_decision"] = self._decision("cancelled", "本次唤醒已作废", reason, job)
        task = self._tasks.get(umo)
        if task is not None and not task.done():
            task.cancel()
        return [active.get("run")]

    def _schedule_run_cancel(self, run: Any) -> None:
        async def cancel() -> None:
            try:
                # AgentRun.cancel lets the owning runtime settle and persist history.
                await asyncio.wait_for(run.cancel(), timeout=12.0)
                logger.info("[agent_wakeup] Native agent run cancellation settled")
            except TimeoutError:
                logger.warning("[agent_wakeup] Native run cancellation still settling after 12s")
            except Exception:
                logger.exception("[agent_wakeup] Native run cancellation failed")

        task = asyncio.create_task(cancel(), name="agent-wakeup-cancel-run")
        self._cancel_tasks.add(task)
        task.add_done_callback(self._cancel_tasks.discard)

    @staticmethod
    def _decision(action: str, title: str, detail: str, job: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "at": time.time(),
            "action": action,
            "title": title,
            "detail": detail,
            "mode": (job or {}).get("mode"),
            "job_id": (job or {}).get("id"),
        }

    # ------------------------------------------------------------------
    # Native main-agent wake and delivery gate
    # ------------------------------------------------------------------
    def _wake_input(self, mode: str, now: float, chat: dict[str, Any]) -> str:
        tz = self._tz()
        clock = datetime.fromtimestamp(now, tz).strftime("%Y-%m-%d %H:%M:%S")
        last = chat.get("last_user_at")
        if last is not None:
            minutes = max(0.0, (now - float(last)) / 60)
            elapsed = f"约 {minutes:.1f} 分钟" if minutes >= 1 else f"约 {minutes * 60:.0f} 秒"
            since = f"从对方上一次给你发消息起，你们已沉默{elapsed}。"
        else:
            since = "调度器还没有该会话的上一条用户消息时间。"
        lead = "这是手动发起的主动陪伴检查。" if mode == "manual" else "这是按动态沉默窗到点触发的主动陪伴检查。"
        return (
            f"{INTERNAL_TAG}\n"
            f"现在是 {clock}（{self.cfg['timezone']}）。{since}{lead}\n"
            "这条是插件写给你的内部说明，不是对方发来的新消息。请沿用你本来的身份、你们当前私聊会话的历史与长期记忆自己判断：可以自然地对她说点什么，也可以决定不打扰。若对方明确说过别打扰、想安静或不要主动找她，请尊重她的意思，这次选择沉默。\n"
            f"若你选择不说话，最终回复只输出 {SILENT_MARKER}，不要输出任何其他文字，插件会拦截它且不会发送或展示给对方。\n"
            "若你决定说话，直接写要发给她的话；最终回复会原样送到你们的私聊。需要查资料或使用工具时，按你平时的方式使用即可。"
        )

    def _spawn_wake_locked(self, umo: str, job_id: str, mode: str) -> None:
        now = time.time()
        self.state["jobs"][job_id] = {
            "id": job_id,
            "umo": umo,
            "mode": mode,
            "state": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "detail": "等待原生主 Agent 接手",
        }
        self._trim_jobs_locked()
        generation = self._next_generation(umo)
        self._active[umo] = {"job_id": job_id, "generation": generation, "run": None, "mode": mode}
        task = asyncio.create_task(
            self._execute_wake(umo, job_id, generation, mode),
            name=f"agent-wakeup-{mode}-{job_id[:8]}",
        )
        self._tasks[umo] = task

        def forget(done: asyncio.Task[Any]) -> None:
            if self._tasks.get(umo) is done:
                self._tasks.pop(umo, None)
            if not done.cancelled() and done.exception() is not None:
                logger.error("[agent_wakeup] Wake task ended with %r", done.exception())

        task.add_done_callback(forget)

    def _trim_jobs_locked(self) -> None:
        jobs = self.state.get("jobs", {})
        if len(jobs) <= 60:
            return
        finished = sorted(
            (job for job in jobs.values() if job.get("state") in FINAL_JOB_STATES),
            key=lambda job: float(job.get("finished_at") or 0),
        )
        for job in finished[: len(jobs) - 60]:
            jobs.pop(job.get("id"), None)

    def _is_current(self, umo: str, generation: int, job_id: str) -> bool:
        active = self._active.get(umo)
        return bool(
            active
            and active.get("job_id") == job_id
            and self._generation.get(umo) == generation
            and not self._stopping
        )

    async def _finish_job(
        self, umo: str, job_id: str, generation: int, state: str, title: str, detail: str, *,
        delivered: bool = False, force: bool = False, woke: bool | None = None,
    ) -> None:
        async with self._lock:
            job = self.state["jobs"].get(job_id)
            if not job:
                return
            if job.get("state") in FINAL_JOB_STATES and not force:
                return
            if job.get("state") != "sending" and not self._is_current(umo, generation, job_id) and state not in {"failed", "cancelled"}:
                return
            now = time.time()
            job.update(state=state, finished_at=now, detail=detail)
            chat = self.state["chats"].setdefault(umo, self._blank_chat())
            if woke is None:
                woke = state in {"sent", "silent"}
            if delivered or woke:
                await self._rollover_daily_locked(now)
            if delivered:
                self.state["daily_sent"] = int(self.state.get("daily_sent", 0)) + 1
                self.state["last_proactive_at"] = now
                chat["last_error"] = None
            elif state == "failed":
                chat["last_error"] = detail
            if woke:
                # The native agent actually completed a turn and either spoke
                # or chose silence. Delivery failures after that choice still
                # consumed one wake, but do not consume a successful send.
                self.state["daily_wakes"] = int(self.state.get("daily_wakes", 0)) + 1
                chat["last_wake_at"] = now
                chat["last_error"] = None if state == "silent" else chat.get("last_error")
            if woke and not self._stopping and self.cfg["enabled"] and umo in self.cfg["whitelist"]:
                self._arm_next_round_locked(umo, now, "after_wake")
            self.state["last_decision"] = self._decision(state, title, detail, job)
            self._trim_jobs_locked()
            await self._persist_locked()
            self._scheduler_event.set()

    async def _execute_wake(self, umo: str, job_id: str, generation: int, mode: str) -> None:
        run: Any = None
        sending = False
        try:
            if not self._is_current(umo, generation, job_id):
                return
            tz = self._tz()
            now = time.time()
            cid = await self.context.conversations.get_curr_conversation_id(umo)
            if not cid:
                raise RuntimeError("该私聊没有已存在的主 Agent 会话；没有新建临时会话")
            async with self._lock:
                job = self.state["jobs"].get(job_id)
                if not job or not self._is_current(umo, generation, job_id):
                    return
                job.update(state="running", started_at=now, detail="正在叫醒现有私聊主 Agent…")
                await self._persist_locked()
                chat_snapshot = dict(self.state["chats"].get(umo, {}))
            prompt = self._wake_input(mode, now, chat_snapshot)
            # Public native SDK: same UMO, same selected existing conversation,
            # main configured runtime, agent tools and native memory plugins.
            run = await self.context.agent.run_turn(
                umo=umo,
                conversation_id=cid,
                input_message=[PlainInput(text=prompt)],
                send_to_user=False,
                metadata={"source": PLUGIN_NAME, "job_id": job_id, "mode": mode},
            )
            active = self._active.get(umo)
            if active and active.get("job_id") == job_id:
                active["run"] = run
            if not self._is_current(umo, generation, job_id):
                self._schedule_run_cancel(run)
                return
            result = await run.result()
            if not self._is_current(umo, generation, job_id):
                return
            status = getattr(result.status, "value", result.status)
            if status != "completed":
                error = getattr(getattr(result, "error", None), "message", None) or getattr(result, "reason", None) or str(status)
                raise RuntimeError(f"主 Agent 本轮未正常完成（{status}）：{error}")

            final_text = result.text.strip()
            if final_text == SILENT_MARKER:
                await self._finish_job(
                    umo, job_id, generation, "silent", "机器人选择沉默", "主 Agent 只输出了约定沉默标记；插件已拦截，没有发送消息。"
                )
                logger.info("[agent_wakeup] main agent chose silence for %s", umo)
                return
            if not final_text:
                raise RuntimeError("主 Agent 返回了空回复且没有沉默标记，未发送")
            if SILENT_MARKER in final_text:
                # Never leak the internal control token if a model wraps it
                # with accidental formatting or explanatory prose.
                cleaned_parts = []
                for part in result.content:
                    if isinstance(part, PlainOutput):
                        text = part.text.replace(SILENT_MARKER, "").strip()
                        if text:
                            cleaned_parts.append(PlainOutput(text=text))
                    else:
                        cleaned_parts.append(part)
                if not cleaned_parts or not any(isinstance(part, PlainOutput) for part in cleaned_parts):
                    await self._finish_job(
                        umo, job_id, generation, "silent", "机器人选择沉默", "回复只含沉默控制标记（含空白或格式包装）；插件已拦截，没有发送消息。"
                    )
                    return
                chain = chain_from_content(cleaned_parts)
            else:
                chain = chain_from_content(result.content)

            # Delivery gate: once a send starts it is committed and accounted
            # truthfully; before that, an inbound message invalidates it.
            async with self._lock:
                job = self.state["jobs"].get(job_id)
                if not job or not self._is_current(umo, generation, job_id):
                    return
                job.update(state="sending", detail="主 Agent 已决定开口，正在投递到原私聊…")
                await self._persist_locked()
            sending = True
            await self.context.send_message(umo, chain)
            await self._finish_job(
                umo, job_id, generation, "sent", "机器人决定开口，已发送",
                "主 Agent 的回复已由 AstrBot 投递到原私聊会话。", delivered=True,
            )
            sending = False
            logger.info("[agent_wakeup] main agent spoke and delivery succeeded for %s", umo)
        except asyncio.CancelledError:
            if sending:
                await asyncio.shield(self._finish_job(
                    umo, job_id, generation, "failed", "发送结果不确定",
                    "投递阶段被插件停用或重载中断；可能已到平台，未计作已发送。", force=True, woke=True,
                ))
                raise
            if not self._stopping:
                await asyncio.shield(self._finish_job(
                    umo, job_id, generation, "cancelled", "本次唤醒已取消",
                    "唤醒途中上下文已失效，旧结果被废弃。",
                ))
            raise
        except Exception as exc:
            logger.exception("[agent_wakeup] Wake failed for %s", umo)
            # A native send that raised is not counted as delivered. Runtime
            # failures are reported as failures rather than manufactured success.
            await self._finish_job(
                umo, job_id, generation, "failed", "本次唤醒失败" if not sending else "消息投递失败",
                f"{type(exc).__name__}: {exc}", force=sending, woke=sending,
            )
        finally:
            active = self._active.get(umo)
            if active and active.get("job_id") == job_id:
                self._active.pop(umo, None)
            self._scheduler_event.set()

    # ------------------------------------------------------------------
    # Authenticated plugin API (called only by the plugin's own WebUI view)
    # ------------------------------------------------------------------
    def _register_web_apis(self) -> None:
        self.context.register_web_api(f"{API_ROOT}/status", self.api_status, ["GET"], "Active wake runtime status")
        self.context.register_web_api(f"{API_ROOT}/config", self.api_get_config, ["GET"], "Read active wake configuration")
        self.context.register_web_api(f"{API_ROOT}/config/save", self.api_save_config, ["POST"], "Validate and save active wake configuration")
        self.context.register_web_api(f"{API_ROOT}/test", self.api_test, ["POST"], "Wake the existing main agent once for a manual test")
        self.context.register_web_api(f"{API_ROOT}/job", self.api_job, ["GET"], "Read one manual wake job")
        self.context.register_web_api(f"{API_ROOT}/cancel", self.api_cancel, ["POST"], "Cancel a pending wake job")

    async def api_get_config(self):
        return json_response({"config": dict(self.cfg), "defaults": DEFAULT_CONFIG, "server_time": time.time()})

    async def api_status(self):
        try:
            now = time.time()
            async with self._lock:
                changed = await self._rollover_daily_locked(now)
                if changed:
                    await self._persist_locked()
                state = json.loads(json.dumps(self.state, ensure_ascii=False))
                active = {umo: {"job_id": item["job_id"], "mode": item["mode"]} for umo, item in self._active.items()}
            tz = self._tz()
            chats = []
            next_times: list[float] = []
            resume_times: list[float] = []
            pause_reason = None
            if self.cfg["enabled"]:
                for umo in self.cfg["whitelist"]:
                    chat = state["chats"].get(umo, {})
                    attempt = None
                    resume_at = chat.get("resume_at")
                    reason = chat.get("pause_reason")
                    if chat.get("next_due_at") is not None and chat.get("last_wake_round") != chat.get("round_id"):
                        attempt = float(chat["next_due_at"])
                        next_times.append(attempt)
                        next_label = self._clock_label(attempt, tz)
                    elif resume_at is not None:
                        resume_at = float(resume_at)
                        resume_times.append(resume_at)
                        if reason == "quiet_hours":
                            next_label = f"{self._clock_label(resume_at, tz)} 开启下一轮"
                        else:
                            next_label = f"{self._clock_label(resume_at, tz)} 恢复并开启下一轮"
                    else:
                        next_label = "等待开启下一轮"
                    if reason and not pause_reason:
                        pause_reason = reason
                    chats.append({
                        "umo": umo,
                        "last_user_at": chat.get("last_user_at"),
                        "last_user_label": self._clock_label(chat.get("last_user_at"), tz),
                        "sampled_wait_seconds": chat.get("sampled_wait_seconds"),
                        "next_due_at": chat.get("next_due_at"),
                        "next_wake_at": attempt,
                        "next_wake_label": next_label,
                        "resume_at": resume_at,
                        "pause_reason": reason,
                        "last_source": chat.get("last_source"),
                        "active_job_id": active.get(umo, {}).get("job_id"),
                        "last_error": chat.get("last_error"),
                    })
            next_at = min(next_times) if next_times else None
            next_resume_at = min(resume_times) if resume_times else None
            if next_at is not None:
                next_label = self._clock_label(next_at, tz)
            elif not self.cfg["enabled"]:
                next_label = "已暂停"
            elif next_resume_at is not None:
                if pause_reason == "quiet_hours":
                    next_label = f"{self._clock_label(next_resume_at, tz)} 开启下一轮"
                else:
                    next_label = f"{self._clock_label(next_resume_at, tz)} 恢复并开启下一轮"
            else:
                next_label = "等待开启下一轮"
            active_job = None
            for job_id in reversed(list(state["jobs"])):
                job = state["jobs"][job_id]
                if job.get("state") in ACTIVE_JOB_STATES:
                    active_job = {
                        "id": job_id, "mode": job.get("mode"), "state": job.get("state"),
                        "detail": job.get("detail"), "created_at": job.get("created_at"),
                    }
            return json_response({
                "enabled": self.cfg["enabled"],
                "running": self._started and not self._stopping,
                "now": now,
                "now_label": self._clock_label(now, tz),
                "timezone": self.cfg["timezone"],
                "last_proactive_at": state.get("last_proactive_at"),
                "last_proactive_label": self._clock_label(state.get("last_proactive_at"), tz),
                "today_sent": state.get("daily_sent", 0),
                "daily_limit": self.cfg["daily_limit"],
                "today_wakes": state.get("daily_wakes", 0),
                "daily_wake_limit": self.cfg["daily_wake_limit"],
                "next_wake_at": next_at,
                "next_wake_label": next_label,
                "next_resume_at": next_resume_at,
                "pause_reason": pause_reason if self.cfg["enabled"] else None,
                "last_decision": state.get("last_decision"),
                "active_job": active_job,
                "chats": chats,
                "storage_error": state.get("storage_error"),
            })
        except Exception as exc:
            logger.exception("[agent_wakeup] Status endpoint failed")
            return error_response(f"读取状态失败：{exc}", status_code=500)

    async def api_save_config(self):
        payload = await request.json(default={})
        if not isinstance(payload, dict):
            return error_response("配置格式错误", status_code=400)
        raw = payload.get("config")
        if not isinstance(raw, dict):
            raw = {key: payload[key] for key in DEFAULT_CONFIG if key in payload}
        try:
            normalized = self._normalize_config(raw)
        except ValueError as exc:
            return error_response(str(exc), status_code=400)
        async with self._config_lock:
            old_raw = dict(self.config)
            old_cfg = dict(self.cfg)
            try:
                saved = await self.config.save_config_async(replace_config=normalized)
            except Exception as exc:
                logger.exception("[agent_wakeup] Saving configuration raised")
                self.config.clear()
                self.config.update(old_raw)
                return error_response(f"保存失败：{exc}", status_code=500)
            if not saved:
                self.config.clear()
                self.config.update(old_raw)
                return error_response("保存失败：配置未提交", status_code=500)
            self.cfg = normalized
            try:
                for umo in normalized["whitelist"]:
                    await self._bootstrap_chat(umo, time.time())
                cancels: list[Any] = []
                now = time.time()
                async with self._lock:
                    changed = await self._rollover_daily_locked(now)
                    changed_settings = normalized != old_cfg
                    if changed_settings:
                        for umo in list(self._active):
                            job = self.state["jobs"].get(self._active[umo]["job_id"], {})
                            if not normalized["enabled"] or umo not in normalized["whitelist"] or job.get("state") != "sending":
                                cancels.extend(self._abort_wake_locked(umo, "设置已更新，本次唤醒按新设置作废"))
                    window_changed = (
                        normalized["min_silence_minutes"] != old_cfg.get("min_silence_minutes")
                        or normalized["max_silence_minutes"] != old_cfg.get("max_silence_minutes")
                    )
                    if window_changed:
                        for umo in normalized["whitelist"]:
                            chat = self.state["chats"].get(umo)
                            if not chat or chat.get("next_due_at") is None:
                                continue
                            base = chat.get("round_started_at")
                            if base is None:
                                base = chat.get("last_user_at")
                            if base is None:
                                continue
                            lo = float(base) + normalized["min_silence_minutes"] * 60
                            hi = float(base) + normalized["max_silence_minutes"] * 60
                            if not lo <= float(chat["next_due_at"]) <= hi:
                                wait = self._sample_wait()
                                chat["sampled_wait_seconds"] = round(wait, 3)
                                chat["next_due_at"] = float(base) + wait
                                changed = True
                    if normalized["enabled"]:
                        for umo in normalized["whitelist"]:
                            chat = self.state["chats"].get(umo)
                            if chat is None:
                                continue
                            if not old_cfg.get("enabled"):
                                # Re-enabling starts a fresh round instead of firing an old due time from a paused period.
                                changed = self._arm_next_round_locked(umo, now, "config_resume") or changed
                                continue
                            if self._caps_full():
                                changed = self._pause_for_caps_locked(chat, now) or changed
                                continue
                            if chat.get("next_due_at") is not None:
                                due = float(chat["next_due_at"])
                                late_in_quiet = due <= now and self._quiet_at(now)
                                if self._quiet_at(due) or late_in_quiet:
                                    moment = datetime.fromtimestamp(now if late_in_quiet else due, self._tz())
                                    resume_at = self._after_quiet(moment, self.cfg).timestamp()
                                    changed = self._pause_for_quiet_locked(chat, resume_at) or changed
                                continue
                            reason = chat.get("pause_reason")
                            if reason is not None or chat.get("resume_at") is not None:
                                if reason == "quiet_hours" and self._quiet_at(now):
                                    moment = self._after_quiet(datetime.fromtimestamp(now, self._tz()), self.cfg)
                                    changed = self._pause_for_quiet_locked(chat, moment.timestamp()) or changed
                                else:
                                    self._arm_next_round_locked(umo, now, "config_resume")
                                    changed = True
                            else:
                                self._arm_next_round_locked(umo, now, "config_resume")
                                changed = True
                    await self._persist_locked()
                for run in cancels:
                    if run is not None:
                        self._schedule_run_cancel(run)
                self._scheduler_event.set()
                warnings = [self.state["storage_error"]] if self.state.get("storage_error") else []
                logger.info("[agent_wakeup] configuration saved; enabled=%s contacts=%d", normalized["enabled"], len(normalized["whitelist"]))
                return json_response({"saved": True, "config": dict(self.cfg), "warnings": warnings, "server_time": time.time()})
            except Exception as exc:
                logger.exception("[agent_wakeup] Applying saved configuration failed")
                # The configuration itself is committed; report the distinct
                # runtime problem plainly and leave the scheduler able to retry.
                self._scheduler_event.set()
                return error_response(f"配置已写入，但立即应用时出错：{exc}", status_code=500)

    async def api_test(self):
        payload = await request.json(default={})
        if not isinstance(payload, dict):
            payload = {}
        umo = str(payload.get("umo") or "").strip()
        if not umo:
            if not self.cfg["whitelist"]:
                return error_response("请先在配置中填写白名单私聊", status_code=400)
            umo = self.cfg["whitelist"][0]
        if umo not in self.cfg["whitelist"]:
            return error_response("手动唤醒也仅允许白名单内的私聊", status_code=403)
        if not self._started or self._stopping:
            return error_response("插件当前未运行", status_code=503)
        try:
            async with self._lock:
                now = time.time()
                changed = await self._rollover_daily_locked(now)
                limit_reason = self._cap_reason()
                if changed:
                    await self._persist_locked()
                if limit_reason is not None:
                    if limit_reason == "daily_sent_limit":
                        text = "今日主动发送次数已达上限，次日恢复后再试"
                    else:
                        text = "今日唤醒次数已达上限，次日恢复后再试"
                    return json_response({"accepted": False, "limit_reached": True, "reason": limit_reason, "message": text}, status_code=429)
                task = self._tasks.get(umo)
                if task is not None and not task.done():
                    active = self._active.get(umo, {})
                    return json_response({"accepted": False, "busy": True, "job_id": active.get("job_id"), "state": "running", "message": "同一会话已有唤醒正在进行"}, status_code=409)
                cid = await self.context.conversations.get_curr_conversation_id(umo)
                if not cid:
                    return error_response("这个私聊还没有已存在的主 Agent 会话，未创建新会话", status_code=409)
                job_id = uuid.uuid4().hex
                self._spawn_wake_locked(umo, job_id, "manual")
                await self._persist_locked()
            return json_response({"accepted": True, "job_id": job_id, "state": "queued", "message": "已叫醒机器人，等待他自己决定"})
        except Exception as exc:
            logger.exception("[agent_wakeup] Manual wake submission failed")
            return error_response(f"手动唤醒失败：{exc}", status_code=500)

    async def api_job(self):
        job_id = str(request.query.get("job_id", "") or "")
        async with self._lock:
            job = self.state["jobs"].get(job_id)
            if job is None:
                return error_response("找不到这次唤醒记录", status_code=404)
            return json_response({"job": dict(job), "server_time": time.time()})

    async def api_cancel(self):
        payload = await request.json(default={})
        job_id = str(payload.get("job_id", "") or "") if isinstance(payload, dict) else ""
        async with self._lock:
            job = self.state["jobs"].get(job_id)
            if job is None:
                return error_response("找不到这次唤醒记录", status_code=404)
            if job.get("state") not in ACTIVE_JOB_STATES or job.get("state") == "sending":
                return json_response({"cancelled": False, "job": dict(job)})
            cancels = self._abort_wake_locked(job["umo"], "已手动取消本次唤醒")
            await self._persist_locked()
        for run in cancels:
            if run is not None:
                self._schedule_run_cancel(run)
        self._scheduler_event.set()
        return json_response({"cancelled": True, "job": dict(self.state["jobs"].get(job_id, job))})
