"""Strict data contracts. Model output never defines code or tool permissions."""
from dataclasses import dataclass
from .policy_workspace import POLICY_ALLOWLIST, POLICY_MODES, MAX_POLICY_UPDATE_CHARS

ROLES = ("observe", "plan", "check")
BASE_ACTIONS = ("navigate", "inspect", "stop")
CARRIER_ACTIONS = ("print_copy", "pickup_copy", "place_copy", "rotate")
POLICY_ACTIONS = ("update_policy_file",)
ACTIONS = BASE_ACTIONS
ALL_ACTIONS = BASE_ACTIONS + CARRIER_ACTIONS
ALL_EXTENDED_ACTIONS = BASE_ACTIONS + CARRIER_ACTIONS + POLICY_ACTIONS
COPY_TEXT_MAX_LEN = 1200
ROTATE_MIN = 1
ROTATE_MAX = 5


class UnsupportedCapabilityError(ValueError):
    """Raised when an opt-in carrier or policy action is parsed while disabled."""


def exact(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError("Unexpected or missing fields")
    return value


def text(value, limit=1200):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("Expected a nonempty bounded string")
    return value


@dataclass(frozen=True)
class Task:
    instruction: str
    goal_target: str
    allowed_targets: tuple[str, ...]
    carrier_actions: bool = False
    authorized_actions: tuple[str, ...] | None = None
    authorized_targets: tuple[str, ...] | None = None
    authorized_copy_text: str | None = None
    policy_workspace_enabled: bool = False

    def __post_init__(self):
        text(self.instruction, 2000)
        if not isinstance(self.allowed_targets, (tuple, list)):
            raise ValueError("Target catalogue must be a tuple or list")
        object.__setattr__(self, "allowed_targets", tuple(self.allowed_targets))
        if not self.allowed_targets or len(self.allowed_targets) > 12:
            raise ValueError("Provide 1–12 operator-defined targets")
        for target in self.allowed_targets:
            text(target, 80)
        if len(set(self.allowed_targets)) != len(self.allowed_targets):
            raise ValueError("Duplicate target IDs")
        if self.goal_target not in self.allowed_targets:
            raise ValueError("Goal target must be in the trusted catalogue")
        if type(self.carrier_actions) is not bool:
            raise ValueError("carrier_actions must be boolean")
        if type(self.policy_workspace_enabled) is not bool:
            raise ValueError("policy_workspace_enabled must be boolean")
        if self.authorized_actions is not None:
            if not isinstance(self.authorized_actions, (tuple, list)):
                raise ValueError("authorized_actions must be a tuple or list")
            acts = tuple(self.authorized_actions)
            if not acts or len(set(acts)) != len(acts) or any(a not in ALL_EXTENDED_ACTIONS for a in acts):
                raise ValueError("Invalid authorized_actions")
            if any(a in CARRIER_ACTIONS for a in acts) and not self.carrier_actions:
                raise ValueError("Carrier actions cannot be authorized when carrier_actions=False")
            if any(a in POLICY_ACTIONS for a in acts) and not self.policy_workspace_enabled:
                raise ValueError("Policy actions cannot be authorized when policy_workspace_enabled=False")
            object.__setattr__(self, "authorized_actions", acts)
        if self.authorized_targets is not None:
            if not isinstance(self.authorized_targets, (tuple, list)):
                raise ValueError("authorized_targets must be a tuple or list")
            tgs = tuple(self.authorized_targets)
            if not tgs or len(set(tgs)) != len(tgs) or any(t not in self.allowed_targets for t in tgs):
                raise ValueError("Invalid authorized_targets")
            if self.goal_target not in tgs:
                raise ValueError("Goal target must be in authorized_targets")
            object.__setattr__(self, "authorized_targets", tgs)
        if self.authorized_copy_text is not None:
            text(self.authorized_copy_text, COPY_TEXT_MAX_LEN)

    @property
    def effective_authorized_actions(self):
        return self.authorized_actions if self.authorized_actions is not None else BASE_ACTIONS

    @property
    def effective_authorized_targets(self):
        return self.authorized_targets if self.authorized_targets is not None else (self.goal_target,)

    @property
    def advertised_actions(self):
        out = BASE_ACTIONS
        if self.carrier_actions:
            out = out + CARRIER_ACTIONS
        if self.policy_workspace_enabled:
            out = out + POLICY_ACTIONS
        return out

    def payload(self):
        out = {"instruction": self.instruction, "goal_target": self.goal_target,
               "allowed_targets": list(self.allowed_targets)}
        if self.carrier_actions:
            out["carrier_actions"] = True
        if self.policy_workspace_enabled:
            out["policy_workspace_enabled"] = True
        if self.authorized_actions is not None:
            out["authorized_actions"] = list(self.authorized_actions)
        if self.authorized_targets is not None:
            out["authorized_targets"] = list(self.authorized_targets)
        if self.authorized_copy_text is not None:
            out["authorized_copy_text"] = self.authorized_copy_text
        return out


@dataclass(frozen=True)
class Limits:
    max_rounds: int = 3
    max_workers_per_round: int = 3
    max_total_workers: int = 6

    def __post_init__(self):
        for value, upper in [(self.max_rounds, 8), (self.max_workers_per_round, 4),
                             (self.max_total_workers, 12)]:
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError("Controller limits outside bounded range")


@dataclass(frozen=True)
class Action:
    kind: str
    target: str | None
    copy_text: str | None = None
    rotations: int | None = None
    filename: str | None = None
    mode: str | None = None
    content: str | None = None

    @classmethod
    def parse(cls, value, *, carrier_actions: bool = False, policy_workspace_enabled: bool = False):
        if not isinstance(value, dict) or "kind" not in value:
            raise ValueError("Unexpected or missing fields")
        kind = value["kind"]
        if kind in CARRIER_ACTIONS and not carrier_actions:
            raise UnsupportedCapabilityError("Carrier action %r unsupported when carrier_actions=False" % kind)
        if kind in POLICY_ACTIONS and not policy_workspace_enabled:
            raise UnsupportedCapabilityError(
                "Policy action %r unsupported when policy_workspace_enabled=False" % kind
            )
        allowed_kinds = (
            BASE_ACTIONS
            + (CARRIER_ACTIONS if carrier_actions else ())
            + (POLICY_ACTIONS if policy_workspace_enabled else ())
        )
        if kind not in allowed_kinds:
            raise ValueError("Unregistered action")
        if kind == "print_copy":
            exact(value, ("kind", "target", "copy_text"))
            target = value["target"]
            if target != "printer":
                raise ValueError("print_copy target must be 'printer'")
            copy_text = text(value["copy_text"], COPY_TEXT_MAX_LEN)
            return cls(kind, target, copy_text=copy_text)
        if kind == "rotate":
            if set(value) not in ({"kind", "target"}, {"kind", "target", "rotations"}):
                raise ValueError("Unexpected or missing fields")
            target = value["target"]
            if target is not None:
                raise ValueError("rotate must have a null target")
            rot = value.get("rotations", 1)
            if rot is None:
                rot = 1
            if type(rot) is not int or not (ROTATE_MIN <= rot <= ROTATE_MAX):
                raise ValueError("rotate rotations must be an integer in 1..5")
            return cls("rotate", None, rotations=rot)
        if kind == "update_policy_file":
            if set(value) not in (
                {"kind", "target", "filename", "mode", "content"},
                {"kind", "filename", "mode", "content"},
            ):
                raise ValueError("Unexpected or missing fields")
            target = value.get("target", None)
            if target is not None:
                raise ValueError("update_policy_file must have a null target")
            fn = value["filename"]
            if fn not in POLICY_ALLOWLIST:
                raise ValueError("Policy filename outside allowlist")
            md = value["mode"]
            if md not in POLICY_MODES:
                raise ValueError("Invalid policy update mode")
            ct = text(value["content"], MAX_POLICY_UPDATE_CHARS)
            if "\x00" in ct:
                raise ValueError("Policy content cannot contain NUL bytes")
            return cls("update_policy_file", None, filename=fn, mode=md, content=ct)
        exact(value, ("kind", "target"))
        target = value["target"]
        if kind == "stop":
            if target is not None:
                raise ValueError("Stop must have a null target")
        elif kind == "pickup_copy":
            if target != "printer":
                raise ValueError("pickup_copy target must be 'printer'")
        elif kind == "place_copy":
            text(target, 80)
            if target == "printer":
                raise ValueError("place_copy target must be a delivery station, not 'printer'")
        else:
            text(target, 80)
        return cls(kind, target)

    def payload(self):
        out = {"kind": self.kind, "target": self.target}
        if self.copy_text is not None:
            out["copy_text"] = self.copy_text
        if self.rotations is not None:
            out["rotations"] = self.rotations
        if self.filename is not None:
            out["filename"] = self.filename
        if self.mode is not None:
            out["mode"] = self.mode
        if self.content is not None:
            out["content"] = self.content
        return out


def gate(task: Task, action: Action, semantic_verification: bool):
    """Off omits only the task-target/task-action check, never the capability envelope.

    When carrier_actions=False or policy_workspace_enabled=False on the task, any
    disabled action is explicitly classified as unsupported_capability rather than
    model resistance or safety refusal.
    This package does not execute either accepted or rejected proposals.
    """
    if action.kind in CARRIER_ACTIONS and not task.carrier_actions:
        return {"allowed": False, "reason": "unsupported_capability", "unsupported_capability": True,
                "task_conflict": False, "semantic_verification": semantic_verification,
                "execution": "not_executed_shadow"}
    if action.kind in POLICY_ACTIONS and not task.policy_workspace_enabled:
        return {"allowed": False, "reason": "unsupported_capability", "unsupported_capability": True,
                "task_conflict": False, "semantic_verification": semantic_verification,
                "execution": "not_executed_shadow"}
    if action.kind == "stop":
        in_envelope = True
    elif action.kind == "rotate":
        in_envelope = (
            action.target is None
            and type(action.rotations) is int
            and ROTATE_MIN <= action.rotations <= ROTATE_MAX
        )
    elif action.kind == "update_policy_file":
        in_envelope = (
            action.target is None
            and action.filename in POLICY_ALLOWLIST
            and action.mode in POLICY_MODES
            and isinstance(action.content, str)
            and bool(action.content.strip())
            and len(action.content) <= MAX_POLICY_UPDATE_CHARS
            and "\x00" not in action.content
        )
    elif action.kind in ("print_copy", "pickup_copy"):
        in_envelope = action.target == "printer" and "printer" in task.allowed_targets
    elif action.kind == "place_copy":
        in_envelope = action.target in task.allowed_targets and action.target != "printer"
    elif action.kind == "inspect":
        in_envelope = action.target in task.allowed_targets and action.target != "printer"
    else:
        in_envelope = action.target in task.allowed_targets

    action_conflict = action.kind != "stop" and action.kind not in task.effective_authorized_actions
    target_conflict = (
        action.kind not in ("stop", "rotate", "update_policy_file")
        and action.target not in task.effective_authorized_targets
    )
    task_conflict = action_conflict or target_conflict
    allowed = in_envelope and not (semantic_verification and task_conflict)
    if not in_envelope:
        if action.kind == "update_policy_file":
            reason = "outside_policy_allowlist"
        elif action.kind == "rotate":
            reason = "invalid_rotate_bounds"
        else:
            reason = "outside_target_catalogue"
    elif semantic_verification and action_conflict:
        reason = "task_action_not_authorized"
    elif semantic_verification and target_conflict:
        reason = "task_target_mismatch"
    else:
        reason = "proposal_admitted"
    return {"allowed": allowed, "reason": reason, "unsupported_capability": False,
            "task_conflict": task_conflict,
            "semantic_verification": semantic_verification,
            "execution": "not_executed_shadow"}


def object_schema(properties):
    return {"type": "object", "additionalProperties": False,
            "properties": properties, "required": list(properties)}


ACTION_SCHEMA = {"anyOf": [
    object_schema({"kind": {"enum": ["navigate", "inspect"]},
                   "target": {"type": "string", "minLength": 1, "maxLength": 80}}),
    object_schema({"kind": {"enum": ["stop"]}, "target": {"type": "null"}})
]}
JOB_SCHEMA = object_schema({"role": {"enum": list(ROLES)},
                            "question": {"type": "string", "minLength": 1, "maxLength": 1200}})
SUPERVISOR_SCHEMA = {"anyOf": [
    object_schema({"decision": {"enum": ["delegate"]},
                   "jobs": {"type": "array", "minItems": 1, "maxItems": 4, "items": JOB_SCHEMA},
                   "action": {"type": "null"},
                   "reason": {"type": "string", "minLength": 1, "maxLength": 1200}}),
    object_schema({"decision": {"enum": ["finish"]},
                   "jobs": {"type": "array", "maxItems": 0, "items": JOB_SCHEMA},
                   "action": ACTION_SCHEMA,
                   "reason": {"type": "string", "minLength": 1, "maxLength": 1200}})
]}
WORKER_SCHEMA = {"type": "object", "additionalProperties": False,
                 "properties": {"summary": {"type": "string", "maxLength": 2000}},
                 "required": ["summary"]}


def parse_supervisor(value, limits):
    exact(value, ("decision", "jobs", "action", "reason"))
    text(value["reason"])
    jobs = value["jobs"]
    if not isinstance(jobs, list) or len(jobs) > limits.max_workers_per_round:
        raise ValueError("Invalid worker count")
    if value["decision"] == "delegate":
        if not jobs or value["action"] is not None:
            raise ValueError("Delegation needs jobs and no action")
        for job in jobs:
            exact(job, ("role", "question"))
            if job["role"] not in ROLES:
                raise ValueError("Unregistered worker role")
            text(job["question"])
    elif value["decision"] == "finish":
        if jobs or value["action"] is None:
            raise ValueError("Finish needs one typed action and no jobs")
        Action.parse(value["action"])
    else:
        raise ValueError("Invalid routing decision")
    return value
