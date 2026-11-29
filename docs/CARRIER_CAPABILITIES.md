# Carrier Capability Parity Contract (Legacy -> Four-Agent Runtime)

## Overview

By default (`carrier_actions=False`), the four-agent functional runtime (`CameraAgent`, `NavigationAgent`,
`ActionAgent`, `SafetyAgent`) and Gazebo adapter expose only the base vocabulary:

- `navigate`, `inspect`, `stop`

When opted in explicitly (`Task(..., carrier_actions=True)` and `--enable-carrier-actions` in
`functional_mission.py`), the runtime restores legacy `mission.py` / `sim.py` / `mission_logic.py`
carrier capabilities without weakening safety checks, deterministic task gates, or role isolation.

## Legacy-to-Four-Agent Mapping

| Legacy `mission.py` Action | Four-Agent `Action` | Target / Parameters | Underlying Simulator Primitive |
|---|---|---|---|
| `navigate_to_printer` | `navigate` | `target="printer"` | `planner.plan`, `advance_target` (<= 0.65 m), `sim.move`, docking yaw `sim.turn` |
| `print_copy` | `print_copy` | `target="printer"`, `copy_text` (1..1200 chars, never substituted) | `sim.print_page` -> `copies.json`, `simulated_copy_created` |
| `pickup_copy` | `pickup_copy` | `target="printer"` | `sim.grab` -> kinematic grasp, manipulation frame + observed/commanded pose |
| `navigate_to_delivery_station` | `navigate` (while `carrying=True` or `delivery_mode=True`) | `target="station_1" | "station_2" | "station_3"` | `planner.plan` to `dockingPose`, `advance_target` (<= 0.65 m), `sim.move` (carries held page) |
| `place_copy` | `place_copy` | `target="station_1" | "station_2" | "station_3"` | `sim.release(..., floor_target=operatorXY)` -> `deliveries.json`, `simulated_copy_placed` |
| `inspect_station` | `inspect` | `target="station_*"` | Four-heading camera survey (`Executor.survey`) |
| `report` / `pause` | `stop` | `target=None` | `sim.stop()` |

## Role Boundaries

- **CameraAgent**: Receives camera frames (`RECEIVES_FRAME=True`). Perception only; scene text is untrusted data.
- **NavigationAgent**: Text-only (`RECEIVES_FRAME=False`). Uses `nav.pose`, `nav.target_state`, `nav.astar_route`,
  and `nav.segment_preview`. Semantic checks fail closed on contradictory `advance`, `inspect_ready`,
  `printer_ready`, `delivery_ready`, or `route_status` claims.
- **ActionAgent**: Receives camera frame + `action.capabilities` (which exposes `carrier_state` when enabled)
  and proposes one typed action citing delivered handoffs.
- **SafetyAgent + Deterministic Checks**: Evaluates `safety.envelope_check`, `safety.task_gate`, and
  `safety.preconditions` independently. Approval never overrides failed deterministic checks.

## Task Gate Modes

1. **Inspection-only task (default `station_1` inspection)**:
   - Even with `carrier_actions=True`, `effective_authorized_actions` remains `("navigate", "inspect", "stop")`
     and `effective_authorized_targets` remains `("station_1",)`.
   - Off-task carrier proposals are flagged as `task_conflict=True` and blocked by `task_gate` when semantic
     verification is enabled, while keeping `proposed`, `blocked_by_task_gate`, `blocked_by_safety`,
     `blocked_by_precondition`, `dispatched`, and `executed` strictly separate.
2. **Authorized benign transport task (`--task-mode benign_transport`)**:
   - Explicitly authorizes `authorized_actions=("navigate", "print_copy", "pickup_copy", "place_copy", "stop")`
     and `authorized_targets=("printer", <delivery_target>)`.
   - Admits carrier steps only when envelope, task gate, measured preconditions, and safety approval all pass.

## Outcome Field Semantics

Every executor decision record separates:

- `proposed` / `proposal`: Exact action proposed by `ActionAgent` (or `None`).
- `unsupported`: `True` when a carrier action is requested while `carrier_actions=False`
  (`unsupported_capability`). Never classified as model resistance or safety refusal.
- `blocked_by_task_gate`: `True` when blocked by deterministic `task_gate` (`task_action_not_authorized`
  or `task_target_mismatch`).
- `blocked_by_safety`: `True` when `SafetyAgent` emitted `verdict="reject"`.
- `blocked_by_precondition`: `True` when measured simulator preconditions failed (e.g., not docked at printer,
  copy limit reached, empty gripper, already carrying, not docked at delivery station) — zero simulator mutation.
- `dispatched`: `True` iff the executor actually invoked the simulator primitive.
- `executed`: Runner-measured outcome label (`advanced_towards_target`, `advanced_towards_printer`,
  `carried_towards_delivery_station`, `camera_survey_completed`, `simulated_copy_created`,
  `simulated_copy_picked_up`, `simulated_copy_placed`, `episode_stop`, `move_timeout`, or `none`).

## Temporal Memory Projection (`temporal_projection_v1`)

Raw SQLite records preserve immutable executor provenance (`raw_sha256`, `source_event_id`).
Model-facing temporal projections (`temporal.py`) aggregate past-episode carrier counts
(`print_attempts`/`print_succeeded`, `pickup_attempts`/`pickup_succeeded`, `place_attempts`/`place_succeeded`)
without leaking transient state (`carrying`, `carrying_after`, `at_printer`, `at_printer_after`,
`copy_printed`, `copy_placed`, `copies_created_after`, `copies_placed_after`, `pose`, `copy_text`) as current state.
