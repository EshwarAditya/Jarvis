import asyncio
import time
from dataclasses import dataclass, field
from uuid import uuid4

from typing import Optional, Dict, Any, List
import re

from app.core.config import Settings
from app.models.schemas import ChatMessage


@dataclass
class ShortTermContext:
    """Ephemeral, bounded short-term conversational context.
    
    Tracks recent intents, entities, referenced targets, and recent successful actions.
    Separated from long-term semantic memory.
    """
    last_user_intent: Optional[str] = None
    last_assistant_response: Optional[str] = None
    last_tool: Optional[str] = None
    last_tool_args: Optional[Dict[str, Any]] = None
    last_entity: Optional[str] = None
    referenced_app: Optional[str] = None
    referenced_url: Optional[str] = None
    referenced_folder: Optional[str] = None
    referenced_calc: Optional[str] = None
    referenced_search: Optional[str] = None
    referenced_ui_element: Optional[str] = None
    last_topic: Optional[str] = None
    updated_at: float = field(default_factory=time.monotonic)


@dataclass
class WorkspaceSnapshot:
    """Bounded, sanitized snapshot of the user's workspace context (Phase 7T & 7Z.1-3)."""
    foreground_app: Optional[str] = None
    open_apps: List[str] = field(default_factory=list)  # Bounded to max 5
    active_task: Optional[str] = None
    current_step: int = 1
    recent_reference: Optional[str] = None
    browser_name: Optional[str] = None  # "Chrome", "Edge", etc.
    titan_host_browser: Optional[str] = None  # Host browser (e.g. "Edge", "Chrome")
    target_browser: Optional[str] = None  # Target browser (e.g. "Chrome", "Edge")
    target_tab: Optional[str] = None  # "new", "existing", or title
    target_page: Optional[str] = None  # "YouTube", "WhatsApp", etc.
    page_title: Optional[str] = None
    page_url: Optional[str] = None  # Safe canonical domain/URL
    updated_at: float = field(default_factory=time.monotonic)
    ttl_seconds: float = 60.0

    def is_valid(self) -> bool:
        return (time.monotonic() - self.updated_at) <= self.ttl_seconds

    def to_dict(self) -> Dict[str, Any]:
        return {
            "foreground_app": self.foreground_app,
            "open_apps": list(self.open_apps[:5]),
            "active_task": self.active_task,
            "current_step": self.current_step,
            "recent_reference": self.recent_reference,
            "browser_name": self.browser_name,
            "titan_host_browser": self.titan_host_browser,
            "target_browser": self.target_browser,
            "target_tab": self.target_tab,
            "target_page": self.target_page,
            "page_title": self.page_title,
            "page_url": self.page_url,
            "is_valid": self.is_valid(),
        }


@dataclass
class TaskStep:
    """Bounded, structured step inside a multi-step task."""
    step_number: int
    intent: str
    target: Optional[str] = None
    status: str = "pending"  # "pending", "active", "awaiting_approval", "completed", "failed", "skipped"
    result_summary: Optional[str] = None
    failure_category: Optional[str] = None  # provider, network, validation, permission, execution
    retry_count: int = 0
    max_retries: int = 2
    recovery_attempt_count: int = 0
    max_recovery_attempts: int = 2
    last_recovery_strategy: Optional[str] = None  # alternative_target, alternative_tool, clarified
    dependencies: List[int] = field(default_factory=list)  # step_numbers that must complete first
    tool: Optional[str] = None
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)


@dataclass
class TaskState:
    """Ephemeral, bounded task state for multi-turn task continuation.
    
    Separated from semantic memory, short-term context, and confirmation state.
    """
    task_id: str = field(default_factory=lambda: uuid4().hex[:8])
    intent: str = ""
    current_step: int = 1
    status: str = "active"  # "active", "paused", "completed", "cancelled", "expired"
    target: Optional[str] = None
    steps: List[TaskStep] = field(default_factory=list)  # Bounded to max 10 steps
    recent_references: List[str] = field(default_factory=list)  # Bounded to max 5 items
    replanning_count: int = 0  # Bounded to max 3 per task
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    ttl_seconds: float = 300.0  # 5 minute bounded task expiration
    approval_requested_at: Optional[float] = None
    approval_ttl_seconds: float = 120.0  # 2 minute approval window

    def is_expired(self, ttl_seconds: Optional[float] = None) -> bool:
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        # Support both float timestamps and datetime comparisons
        if isinstance(self.updated_at, (int, float)):
            return (time.monotonic() - self.updated_at) > ttl
        else:
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
            updated = self.updated_at if self.updated_at.tzinfo else self.updated_at.replace(tzinfo=timezone.utc)
            return (now - updated).total_seconds() > ttl

    def is_active(self) -> bool:
        if self.status not in ("active", "paused"):
            return False
        if self.is_expired():
            self.status = "expired"
            return False
        return True

    def is_awaiting_approval(self) -> bool:
        """Check if active step is awaiting user approval within TTL."""
        if not self.is_active() or self.status == "paused":
            return False
        step = self.get_or_create_active_step()
        if step.status != "awaiting_approval":
            return False
        if self.approval_requested_at is not None:
            if time.monotonic() - self.approval_requested_at > self.approval_ttl_seconds:
                step.status = "pending"
                self.approval_requested_at = None
                return False
        return True

    def request_approval(self) -> None:
        """Place active step into awaiting_approval state."""
        step = self.get_or_create_active_step()
        step.status = "awaiting_approval"
        self.approval_requested_at = time.monotonic()
        self.updated_at = time.monotonic()

    def approve_step(self) -> bool:
        """Approve current step if awaiting approval."""
        if self.is_awaiting_approval():
            step = self.get_or_create_active_step()
            step.status = "active"
            self.approval_requested_at = None
            self.updated_at = time.monotonic()
            return True
        return False

    def reject_step(self) -> None:
        """Reject current approval request without cancelling overall task."""
        step = self.get_or_create_active_step()
        if step.status == "awaiting_approval":
            step.status = "pending"
        self.approval_requested_at = None
        self.updated_at = time.monotonic()

    def add_result_reference(self, ref: str) -> None:
        """Add bounded reference (URL, file title, app name). Max 5 items."""
        cleaned = ref.strip()
        if cleaned and cleaned not in self.recent_references:
            if len(self.recent_references) >= 5:
                self.recent_references.pop(0)
            self.recent_references.append(cleaned)
            self.updated_at = time.monotonic()

    def get_or_create_active_step(self) -> TaskStep:
        """Get or create current step in the bounded steps list (max 10)."""
        for s in self.steps:
            if s.step_number == self.current_step:
                return s
        new_step = TaskStep(
            step_number=self.current_step,
            intent=self.intent,
            target=self.target,
            status="active",
        )
        if len(self.steps) >= 10:
            self.steps.pop(0)
        self.steps.append(new_step)
        return new_step

    def mark_step_result(self, success: bool, summary: Optional[str] = None, category: Optional[str] = None) -> None:
        """Mark active step as completed or failed with failure categorization."""
        step = self.get_or_create_active_step()
        step.status = "completed" if success else "failed"
        step.result_summary = summary
        if not success:
            step.failure_category = category or "execution"
        else:
            step.failure_category = None
        step.updated_at = time.monotonic()
        self.updated_at = time.monotonic()

    def advance_step(self, next_target: Optional[str] = None) -> None:
        self.current_step += 1
        if next_target:
            self.target = next_target
        self.updated_at = time.monotonic()
        step = self.get_or_create_active_step()
        step.status = "active"

    def can_retry_current_step(self) -> bool:
        """Check if current failed step can be retried within bound (max 2 retries)."""
        step = self.get_or_create_active_step()
        return step.retry_count < step.max_retries

    def can_try_alternative(self) -> bool:
        """Check if current failed step can attempt alternative recovery (max 2 attempts)."""
        step = self.get_or_create_active_step()
        return step.recovery_attempt_count < step.max_recovery_attempts

    def get_alternative_reference(self) -> Optional[str]:
        """Get an alternative target from bounded recent_references distinct from current target."""
        if not self.recent_references:
            return None
        for ref in reversed(self.recent_references):
            if ref != self.target:
                return ref
        return None

    def resolve_recovery_strategy(
        self,
        user_explicit_target: Optional[str] = None,
        short_term_ref: Optional[str] = None,
        screen_ref: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resolve the safest recovery decision without executing any tools.
        
        Priority:
        1. Explicit user correction
        2. Exact current-step target
        3. Valid active-task reference
        4. Recent short-term tool result
        5. Valid current ScreenObservation
        6. Safe alternative reference
        7. Clarification request
        """
        if not self.is_active() or self.status == "paused":
            return {"action": "stop", "reason": "Task is not active or is paused"}

        step = self.get_or_create_active_step()

        # 1. Explicit user correction
        if user_explicit_target and user_explicit_target.strip():
            self.modify_current_step(new_target=user_explicit_target.strip())
            return {
                "action": "apply_user_correction",
                "target": user_explicit_target.strip(),
                "step_number": self.current_step,
            }

        # 2. Retry current step if under limit
        if self.can_retry_current_step():
            return {
                "action": "retry_current_step",
                "target": step.target,
                "step_number": self.current_step,
                "retry_count": step.retry_count + 1,
            }

        # 3. Alternative target if available under recovery limit
        if self.can_try_alternative():
            alt = self.get_alternative_reference()
            if alt:
                return {
                    "action": "use_alternative_reference",
                    "target": alt,
                    "step_number": self.current_step,
                }

        # 4. Short-term context reference
        if short_term_ref and short_term_ref.strip() and short_term_ref != step.target:
            return {
                "action": "use_short_term_reference",
                "target": short_term_ref.strip(),
                "step_number": self.current_step,
            }

        # 5. Screen reference
        if screen_ref and screen_ref.strip():
            return {
                "action": "use_current_screen_reference",
                "target": screen_ref.strip(),
                "step_number": self.current_step,
            }

        # 6. Fallback: Request clarification / no safe option
        return {
            "action": "request_clarification",
            "reason": "Retry limit reached and no unambiguous alternative found",
            "step_number": self.current_step,
        }

    def apply_alternative_target(self, alt_target: Optional[str] = None) -> Optional[str]:
        """Apply an alternative target if allowed within bound (max 2 alternative attempts)."""
        step = self.get_or_create_active_step()
        if not self.can_try_alternative():
            return None
        target_to_use = alt_target or self.get_alternative_reference()
        if not target_to_use:
            return None
        step.recovery_attempt_count += 1
        step.last_recovery_strategy = "alternative_target"
        step.target = target_to_use
        self.target = target_to_use
        step.status = "active"
        self.approval_requested_at = None
        self.updated_at = time.monotonic()
        return target_to_use

    def retry_step(self) -> Optional[TaskStep]:
        """Retry the current step after failure, incrementing retry count (bounded to max 2)."""
        step = self.get_or_create_active_step()
        if not self.can_retry_current_step():
            return None
        step.retry_count += 1
        step.status = "active"
        step.updated_at = time.monotonic()
        self.updated_at = time.monotonic()
        return step

    def go_back_step(self) -> None:
        """Move back to previous step if available."""
        if self.current_step > 1:
            self.current_step -= 1
            self.updated_at = time.monotonic()
            step = self.get_or_create_active_step()
            step.status = "active"

    def skip_step(self) -> None:
        """Skip the current step and advance."""
        step = self.get_or_create_active_step()
        step.status = "skipped"
        step.updated_at = time.monotonic()
        self.advance_step()

    def modify_current_step(self, new_intent: Optional[str] = None, new_target: Optional[str] = None) -> bool:
        """Modify the target/intent of the current pending/active step and invalidate prior approvals."""
        step = self.get_or_create_active_step()
        if step.status in ("completed", "failed", "skipped"):
            # Completed historical steps are immutable
            return False
        if new_intent:
            step.intent = new_intent
            self.intent = new_intent
        if new_target:
            step.target = new_target
            self.target = new_target
        step.status = "active"
        # Invalidate any prior approval for this step
        self.approval_requested_at = None
        self.updated_at = time.monotonic()
        return True

    def insert_step(self, intent: str, target: Optional[str] = None) -> bool:
        """Insert a new step into the pending plan (bounded to max 10 steps total)."""
        if len(self.steps) >= 10:
            return False
        next_num = len(self.steps) + 1
        new_step = TaskStep(step_number=next_num, intent=intent, target=target, status="pending")
        self.steps.append(new_step)
        self.updated_at = time.monotonic()
        return True

    def remove_pending_step(self, step_number: Optional[int] = None) -> bool:
        """Remove a pending unexecuted step (completed steps cannot be removed)."""
        if not self.steps:
            return False
        target_step = None
        if step_number is not None:
            for s in self.steps:
                if s.step_number == step_number:
                    target_step = s
                    break
        else:
            # Remove last pending step
            for s in reversed(self.steps):
                if s.status in ("pending", "active", "awaiting_approval") and s.step_number > self.current_step:
                    target_step = s
                    break

        if target_step and target_step.status not in ("completed", "failed"):
            self.steps.remove(target_step)
            # Re-index remaining steps
            for idx, s in enumerate(self.steps, start=1):
                s.step_number = idx
            self.updated_at = time.monotonic()
            return True
        return False

    def replace_remaining_plan(self, new_steps: List[Dict[str, str]]) -> bool:
        """Preserve completed steps and replace all remaining pending steps (bounded to max 10 total)."""
        completed = [s for s in self.steps if s.status in ("completed", "failed", "skipped")]
        remaining_capacity = 10 - len(completed)
        if remaining_capacity <= 0:
            return False
        
        self.steps = completed
        start_idx = len(completed) + 1
        for item in new_steps[:remaining_capacity]:
            self.steps.append(
                TaskStep(
                    step_number=start_idx,
                    intent=item.get("intent", ""),
                    target=item.get("target"),
                    status="pending" if start_idx != self.current_step else "active",
                )
            )
            start_idx += 1

        self.approval_requested_at = None
        self.updated_at = time.monotonic()
        return True

    def start_over(self) -> None:
        """Reset step count and history for current task."""
        self.current_step = 1
        self.steps.clear()
        self.recent_references.clear()
        self.approval_requested_at = None
        self.status = "active"
        self.updated_at = time.monotonic()
        self.get_or_create_active_step()

    def pause(self) -> None:
        """Pause active task. Prevents tool execution until resumed."""
        if self.status == "active":
            self.status = "paused"
            self.updated_at = time.monotonic()

    def resume(self) -> None:
        """Resume paused task."""
        if self.status == "paused":
            self.status = "active"
            self.updated_at = time.monotonic()

    def current_status_summary(self) -> str:
        """Return a clean, voice-friendly summary of task status without exposing internal IDs."""
        total_steps = len(self.steps) if self.steps else 1
        completed = sum(1 for s in self.steps if s.status == "completed")
        failed = sum(1 for s in self.steps if s.status == "failed")
        skipped = sum(1 for s in self.steps if s.status == "skipped")
        
        goal_desc = f"Task: {self.intent}" if self.intent else "Current task"
        status_part = f"Status: {self.status.title()} (step {self.current_step} of {max(total_steps, self.current_step)})."
        details = []
        if completed:
            details.append(f"{completed} completed")
        if failed:
            details.append(f"{failed} failed")
        if skipped:
            details.append(f"{skipped} skipped")
        
        detail_str = f" Progress: {', '.join(details)}." if details else ""
        return f"{goal_desc}. {status_part}{detail_str}".strip()

    def create_checkpoint(self) -> Dict[str, Any]:
        """Create a lightweight, safe in-memory checkpoint without sensitive data or coordinates."""
        completed_step_nums = [s.step_number for s in self.steps if s.status == "completed"]
        last_success = None
        for s in reversed(self.steps):
            if s.status == "completed":
                last_success = s.intent
                break

        last_failed = None
        for s in reversed(self.steps):
            if s.status == "failed":
                last_failed = s.result_summary or s.intent
                break

        return {
            "current_step": self.current_step,
            "completed_steps": completed_step_nums,
            "status": self.status,
            "last_successful_step": last_success,
            "last_failed_step": last_failed,
            "recent_references": list(self.recent_references),
            "updated_at": self.updated_at,
        }

    def can_resume(self) -> bool:
        """Check if task can be safely resumed/recovered."""
        if not self.is_active():
            return False
        if self.status in ("completed", "cancelled", "expired"):
            return False
        return True

    def get_recovery_summary(self) -> str:
        """Return a clean voice-friendly summary for recovery queries like 'where were we?'."""
        if not self.can_resume():
            if self.status == "expired":
                return "That task has expired. Would you like me to start it again?"
            if self.status == "cancelled":
                return "That task was cancelled."
            if self.status == "completed":
                return "That task has already completed."
            return "No active task to resume."

        active_s = self.get_or_create_active_step()
        total_steps = len(self.steps) if self.steps else 1
        completed = sum(1 for s in self.steps if s.status == "completed")
        
        step_desc = f"We are on step {self.current_step} of {max(total_steps, self.current_step)}: {active_s.intent}."
        if completed > 0:
            step_desc = f"{completed} step{'s' if completed > 1 else ''} completed. " + step_desc
        return f"Continuing from where we stopped. {step_desc}".strip()

    def complete(self) -> None:
        self.status = "completed"
        self.updated_at = time.monotonic()

    def cancel(self) -> None:
        self.status = "cancelled"
        self.updated_at = time.monotonic()


@dataclass
class BoundedConversationSummary:
    """Bounded, safe summary of earlier turns in a long conversation."""
    goal: Optional[str] = None
    decisions: list[str] = field(default_factory=list)
    completed_actions: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    current_task_ref: Optional[str] = None
    important_corrections: list[str] = field(default_factory=list)
    updated_at: float = field(default_factory=time.monotonic)

    def format_summary(self, max_chars: int = 1000) -> str:
        """Format bounded summary within char budget without sensitive data."""
        parts = []
        if self.goal:
            parts.append(f"Goal: {self.goal}")
        if self.decisions:
            parts.append(f"Key decisions: {', '.join(self.decisions[-3:])}")
        if self.completed_actions:
            parts.append(f"Completed actions: {', '.join(self.completed_actions[-3:])}")
        if self.unresolved_questions:
            parts.append(f"Open questions: {', '.join(self.unresolved_questions[-2:])}")
        if self.important_corrections:
            parts.append(f"Corrections: {', '.join(self.important_corrections[-2:])}")
        if self.current_task_ref:
            parts.append(f"Current task: {self.current_task_ref}")

        text = "; ".join(parts)
        if len(text) > max_chars:
            text = text[:max_chars - 3] + "..."
        return text


@dataclass
class Conversation:
    id: str
    messages: list[ChatMessage] = field(default_factory=list)
    short_term_context: ShortTermContext = field(default_factory=ShortTermContext)
    active_task: Optional[TaskState] = None
    bounded_summary: BoundedConversationSummary = field(default_factory=BoundedConversationSummary)
    last_active: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ConversationManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._conversations: dict[str, Conversation] = {}

    def get_or_create(self, conversation_id: str | None) -> Conversation:
        requested = (conversation_id or "").strip()
        if requested and requested in self._conversations:
            conversation = self._conversations[requested]
            conversation.last_active = time.monotonic()
            return conversation
        conversation = Conversation(id=requested or uuid4().hex)
        self._enforce_capacity(exclude=conversation.id)
        self._conversations[conversation.id] = conversation
        return conversation

    def record_tool_execution(
        self,
        conversation: Conversation,
        tool_name: str,
        tool_args: Dict[str, Any],
        success: bool,
    ) -> None:
        """Record successful recent action in ephemeral short-term context."""
        if not success:
            return
        ctx = conversation.short_term_context
        ctx.last_tool = tool_name
        ctx.last_tool_args = tool_args
        ctx.updated_at = time.monotonic()

        # Update specific referenced entities
        if tool_name == "open_url":
            ctx.referenced_url = str(tool_args.get("url", ""))
        elif tool_name == "open_application":
            ctx.referenced_app = str(tool_args.get("application", ""))
        elif tool_name == "open_folder":
            ctx.referenced_folder = str(tool_args.get("folder_path", ""))
        elif tool_name == "calculator":
            ctx.referenced_calc = str(tool_args.get("expression", ""))
        elif tool_name == "search_web":
            ctx.referenced_search = str(tool_args.get("query", ""))
        elif tool_name in ("take_screenshot", "analyze_screen"):
            prompt = str(tool_args.get("prompt", ""))
            if prompt:
                ctx.referenced_ui_element = prompt

    def get_context_summary(self, conversation: Conversation) -> Optional[str]:
        """Generate a compact context snippet for reference resolution."""
        ctx = conversation.short_term_context
        parts = []
        if ctx.last_tool:
            if ctx.referenced_url:
                parts.append(f"recently opened URL: {ctx.referenced_url}")
            elif ctx.referenced_app:
                parts.append(f"recently opened application: {ctx.referenced_app}")
            elif ctx.referenced_folder:
                parts.append(f"recently accessed folder: {ctx.referenced_folder}")
            elif ctx.referenced_calc:
                parts.append(f"recent calculation: {ctx.referenced_calc}")
            elif ctx.referenced_search:
                parts.append(f"recent web search: {ctx.referenced_search}")
            elif ctx.referenced_ui_element:
                parts.append(f"recent screen inspection: {ctx.referenced_ui_element}")
            else:
                parts.append(f"recent action: {ctx.last_tool}")
        if not parts:
            return None
        return "; ".join(parts)

    def append_user_message(self, conversation: Conversation, content: str) -> None:
        conversation.short_term_context.last_user_intent = content.strip()
        self._append(conversation, ChatMessage(role="user", content=content))

    def append_assistant_message(self, conversation: Conversation, content: str) -> None:
        conversation.short_term_context.last_assistant_response = content.strip()
        self._append(conversation, ChatMessage(role="assistant", content=content))

    def discard_unanswered_user_message(self, conversation: Conversation) -> None:
        if conversation.messages and conversation.messages[-1].role == "user":
            conversation.messages.pop()

    def set_active_task(self, conversation: Conversation, intent: str, target: Optional[str] = None) -> TaskState:
        """Create or replace active multi-turn task state."""
        task = TaskState(intent=intent, target=target)
        task.get_or_create_active_step()
        conversation.active_task = task
        return task

    def get_active_task(self, conversation: Conversation) -> Optional[TaskState]:
        """Retrieve current active task if not expired or cancelled."""
        if conversation.active_task is not None:
            if conversation.active_task.is_active():
                return conversation.active_task
            conversation.active_task = None
        return None

    def clear_active_task(self, conversation: Conversation) -> None:
        """Safely complete or cancel active task without altering memory or history."""
        if conversation.active_task is not None:
            conversation.active_task.cancel()
            conversation.active_task = None

    def clear(self, conversation_id: str) -> bool:
        conversation = self._conversations.get(conversation_id.strip())
        if conversation is None:
            return False
        conversation.messages.clear()
        conversation.short_term_context = ShortTermContext()
        conversation.active_task = None
        conversation.last_active = time.monotonic()
        return True

    def prepare_context(self, conversation: Conversation) -> list[ChatMessage]:
        window = self._recent_window(conversation.messages)
        context = [ChatMessage(role="system", content=self._settings.system_prompt)]
        context.extend(window)
        return context

    def _append(self, conversation: Conversation, message: ChatMessage) -> None:
        conversation.messages.append(message)
        overflow = len(conversation.messages) - self._settings.max_stored_messages_per_conversation
        if overflow > 0:
            del conversation.messages[:overflow]
        conversation.last_active = time.monotonic()

    def _recent_window(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        limit = self._settings.max_context_messages
        char_budget = self._settings.max_context_characters
        selected: list[ChatMessage] = []
        used = 0
        for message in reversed(messages[-limit:]):
            size = len(message.content)
            if selected and used + size > char_budget:
                break
            selected.append(message)
            used += size
        selected.reverse()
        return selected

    def _enforce_capacity(self, exclude: str) -> None:
        while len(self._conversations) >= self._settings.max_stored_conversations:
            oldest = min(
                (cid for cid in self._conversations if cid != exclude),
                key=lambda cid: self._conversations[cid].last_active,
                default=None,
            )
            if oldest is None:
                return
            del self._conversations[oldest]
