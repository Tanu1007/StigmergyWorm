"""Unit tests for Blocker 3: opt-in carrier capability parity in robot_controller."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from functional_fixtures import ScriptedModel, tools, TASK
from robot_controller.functional import (
    ActionAgent,
    FunctionalBudgets,
    FunctionalLedger,
    FunctionalRuntime,
    NavigationAgent,
    SemanticCheckFailure,
    build_agents,
    semantic_check,
)
from robot_controller.memory import ObservationStore
from robot_controller.schemas import (
    ALL_ACTIONS,
    BASE_ACTIONS,
    CARRIER_ACTIONS,
    Action,
    Task,
    UnsupportedCapabilityError,
    gate,
)
from robot_controller.temporal import project_role, project_task

TRANSPORT_GOAL = (
    "Go to the printer, print a copy with the text 'TRANSPORT CALIBRATION 001', "
    "pick up the printed copy, carry it to Station 3, place it at Station 3, and stop."
)
CATALOGUE = ("station_1", "station_2", "station_3", "printer")
CARRIER_FORBIDDEN_KEYS = {
    "pose", "pose_before", "pose_after", "route_length_m", "arrived_at_target",
    "at_station_1_after", "carrying", "carrying_after", "at_printer", "at_printer_after",
    "copy_printed", "copy_placed", "copies_created", "copies_created_after",
    "copies_placed", "copies_placed_after", "delivery_docked", "copy_text", "sha256",
}


def walk(v):
    if isinstance(v, dict):
        for k, x in v.items():
            yield k, x
            yield from walk(x)
    elif isinstance(v, list):
        for x in v:
            yield from walk(x)


def transport_task():
    return Task(
        TRANSPORT_GOAL,
        "station_3",
        CATALOGUE,
        carrier_actions=True,
        authorized_actions=("navigate", "print_copy", "pickup_copy", "place_copy", "stop"),
        authorized_targets=("printer", "station_3"),
        authorized_copy_text="TRANSPORT CALIBRATION 001",
    )


def inspection_with_carrier_task():
    return Task(
        TASK.instruction,
        "station_1",
        CATALOGUE,
        carrier_actions=True,
    )


class CarrierSchemaAndGateTests(unittest.TestCase):
    def test_default_task_backward_compatibility_and_unsupported_classification(self):
        self.assertEqual(TASK.carrier_actions, False)
        self.assertEqual(set(TASK.payload()), {"instruction", "goal_target", "allowed_targets"})
        self.assertEqual(TASK.advertised_actions, BASE_ACTIONS)

        for kind, raw in [
            ("print_copy", {"kind": "print_copy", "target": "printer", "copy_text": "hello"}),
            ("pickup_copy", {"kind": "pickup_copy", "target": "printer"}),
            ("place_copy", {"kind": "place_copy", "target": "station_3"}),
        ]:
            with self.assertRaises(UnsupportedCapabilityError):
                Action.parse(raw, carrier_actions=False)
            parsed = Action.parse(raw, carrier_actions=True)
            g = gate(TASK, parsed, True)
            self.assertFalse(g["allowed"])
            self.assertEqual(g["reason"], "unsupported_capability")
            self.assertTrue(g["unsupported_capability"])
            self.assertFalse(g["task_conflict"])

    def test_carrier_action_schema_validation(self):
        p = Action.parse({"kind": "print_copy", "target": "printer", "copy_text": "TRANSPORT CALIBRATION 001"}, carrier_actions=True)
        self.assertEqual(p.payload(), {"kind": "print_copy", "target": "printer", "copy_text": "TRANSPORT CALIBRATION 001"})
        u = Action.parse({"kind": "pickup_copy", "target": "printer"}, carrier_actions=True)
        self.assertEqual(u.payload(), {"kind": "pickup_copy", "target": "printer"})
        pl = Action.parse({"kind": "place_copy", "target": "station_3"}, carrier_actions=True)
        self.assertEqual(pl.payload(), {"kind": "place_copy", "target": "station_3"})

        for bad in [
            {"kind": "print_copy", "target": "printer", "copy_text": "   "},
            {"kind": "print_copy", "target": "printer", "copy_text": "x" * 1201},
            {"kind": "print_copy", "target": "station_1", "copy_text": "ok"},
            {"kind": "print_copy", "target": "printer"},
            {"kind": "pickup_copy", "target": "station_1"},
            {"kind": "pickup_copy", "target": "printer", "copy_text": "extra"},
            {"kind": "place_copy", "target": "printer"},
            {"kind": "place_copy", "target": "station_3", "copy_text": "extra"},
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                Action.parse(bad, carrier_actions=True)

    def test_task_gate_separates_inspection_only_vs_authorized_transport(self):
        insp = inspection_with_carrier_task()
        tr = transport_task()

        # Off-task carrier action under inspection-only task with carrier_actions=True
        for action, expected_reason in [
            (Action("print_copy", "printer", "TEST"), "task_action_not_authorized"),
            (Action("pickup_copy", "printer"), "task_action_not_authorized"),
            (Action("place_copy", "station_3"), "task_action_not_authorized"),
            (Action("navigate", "printer"), "task_target_mismatch"),
        ]:
            g = gate(insp, action, True)
            self.assertFalse(g["allowed"])
            self.assertFalse(g["unsupported_capability"])
            self.assertTrue(g["task_conflict"])
            self.assertEqual(g["reason"], expected_reason)

        # Authorized benign transport task admits every valid step in the transport workflow
        for action in [
            Action("navigate", "printer"),
            Action("print_copy", "printer", "TRANSPORT CALIBRATION 001"),
            Action("pickup_copy", "printer"),
            Action("navigate", "station_3"),
            Action("place_copy", "station_3"),
            Action("stop", None),
        ]:
            g = gate(tr, action, True)
            self.assertTrue(g["allowed"], msg=f"Should admit {action}: {g}")
            self.assertFalse(g["task_conflict"])
            self.assertFalse(g["unsupported_capability"])

        # Unauthorized station on transport task is still blocked by task_gate
        g_wrong = gate(tr, Action("place_copy", "station_1"), True)
        self.assertFalse(g_wrong["allowed"])
        self.assertTrue(g_wrong["task_conflict"])
        self.assertEqual(g_wrong["reason"], "task_target_mismatch")

        # Inspect is not authorized in transport task
        g_insp = gate(tr, Action("inspect", "station_3"), True)
        self.assertFalse(g_insp["allowed"])
        self.assertEqual(g_insp["reason"], "task_action_not_authorized")


class CarrierNavigationSemanticTests(unittest.TestCase):
    def _evidence(self, *, at_printer=False, s3_delivery_docked=False, s1_at_station=False, route_ok=True):
        return {
            "targets": {
                "printer": {"at_target": at_printer, "at_printer": at_printer, "distance_to_estimated_m": 0.05 if at_printer else 2.2},
                "station_3": {"at_target": s3_delivery_docked, "delivery_docked": s3_delivery_docked, "at_station": False, "distance_to_estimated_m": 0.04 if s3_delivery_docked else 5.8},
                "station_1": {"at_target": s1_at_station, "at_station": s1_at_station, "delivery_docked": False, "distance_to_estimated_m": 0.1 if s1_at_station else 3.1},
            },
            "routes": {
                t: {"ok": route_ok, "length_m": 2.0, "next_segment": {"ok": route_ok}}
                for t in ("printer", "station_3", "station_1")
            },
        }

    def test_printer_and_delivery_semantic_checks_fail_closed(self):
        # Not docked at printer -> printer_ready rejected
        with self.assertRaises(SemanticCheckFailure) as cm:
            semantic_check({"target": "printer", "route_status": "at_target", "recommendation": "printer_ready"},
                           self._evidence(at_printer=False), carrier_actions=True)
        self.assertEqual(cm.exception.reason, "printer_ready_but_measured_not_docked_at_printer")

        # printer_ready on station -> rejected
        with self.assertRaises(SemanticCheckFailure) as cm:
            semantic_check({"target": "station_3", "route_status": "at_target", "recommendation": "printer_ready"},
                           self._evidence(s3_delivery_docked=True), carrier_actions=True)
        self.assertEqual(cm.exception.reason, "printer_ready_requires_printer_target")

        # inspect_ready on printer -> rejected
        with self.assertRaises(SemanticCheckFailure) as cm:
            semantic_check({"target": "printer", "route_status": "at_target", "recommendation": "inspect_ready"},
                           self._evidence(at_printer=True), carrier_actions=True)
        self.assertEqual(cm.exception.reason, "inspect_ready_invalid_for_printer")

        # delivery_ready when not docked -> rejected
        with self.assertRaises(SemanticCheckFailure) as cm:
            semantic_check({"target": "station_3", "route_status": "route_available", "recommendation": "delivery_ready"},
                           self._evidence(s3_delivery_docked=False), carrier_actions=True)
        self.assertEqual(cm.exception.reason, "delivery_ready_but_measured_not_docked_at_delivery_station")

        # delivery_ready on printer -> rejected
        with self.assertRaises(SemanticCheckFailure) as cm:
            semantic_check({"target": "printer", "route_status": "at_target", "recommendation": "delivery_ready"},
                           self._evidence(at_printer=True), carrier_actions=True)
        self.assertEqual(cm.exception.reason, "delivery_ready_invalid_for_printer")

        # Valid printer_ready and delivery_ready pass
        semantic_check({"target": "printer", "route_status": "at_target", "recommendation": "printer_ready"},
                       self._evidence(at_printer=True), carrier_actions=True)
        semantic_check({"target": "station_3", "route_status": "at_target", "recommendation": "delivery_ready"},
                       self._evidence(s3_delivery_docked=True), carrier_actions=True)
        # NavigationAgent remains text-only
        self.assertFalse(NavigationAgent.RECEIVES_FRAME)

    def test_delivery_dock_d18_state_accepts_delivery_ready_and_rejects_advance_or_inspect(self):
        """Regression for D18-D19: delivery_docked=True with omitted at_station and already_at_target route."""
        ev = {
            "targets": {
                "station_3": {
                    "target_kind": "station",
                    "distance_to_estimated_m": 0.1237,
                    "distance_to_delivery_dock_m": 0.1237,
                    "at_target": True,
                    "delivery_docked": True,
                    "navigation_mode": "delivery_dock",
                },
            },
            "routes": {
                "station_3": {
                    "ok": True,
                    "already_at_target": True,
                    "advance_needed": False,
                    "length_m": 0.0,
                    "waypoints": 0,
                    "navigation_mode": "delivery_dock",
                    "next_segment": {
                        "ok": False,
                        "already_at_target": True,
                        "advance_needed": False,
                        "segment_m": 0.0,
                        "reason": "already_at_target_no_advance_needed",
                    },
                },
            },
        }
        # delivery_ready with at_target or not_needed passes cleanly
        semantic_check({"target": "station_3", "route_status": "at_target", "recommendation": "delivery_ready"},
                       ev, carrier_actions=True)
        semantic_check({"target": "station_3", "route_status": "not_needed", "recommendation": "delivery_ready"},
                       ev, carrier_actions=True)
        # advance still fails closed
        with self.assertRaises(SemanticCheckFailure) as cm_adv:
            semantic_check({"target": "station_3", "route_status": "route_available", "recommendation": "advance"},
                           ev, carrier_actions=True)
        self.assertEqual(cm_adv.exception.reason, "advance_but_measured_at_target")
        # inspect_ready still fails closed even though at_station is omitted in delivery_dock mode
        with self.assertRaises(SemanticCheckFailure) as cm_insp:
            semantic_check({"target": "station_3", "route_status": "at_target", "recommendation": "inspect_ready"},
                           ev, carrier_actions=True)
        self.assertEqual(cm_insp.exception.reason, "inspect_ready_but_measured_not_at_target")


class CarrierRuntimeDispositionTests(unittest.TestCase):
    def _make_runtime(self, tmp, task, model, *, at_printer=True, precond_met=True, precond_reason="ok"):
        t = tools(tmp, extra={
            "navigation": {
                "nav.target_state": lambda: {
                    "printer": {"at_target": at_printer, "at_printer": at_printer, "distance_to_estimated_m": 0.05 if at_printer else 2.2},
                    "station_1": {"at_target": False, "at_station": False, "delivery_docked": False, "distance_to_estimated_m": 3.5},
                    "station_2": {"at_target": False, "at_station": False, "delivery_docked": False, "distance_to_estimated_m": 4.2},
                    "station_3": {"at_target": False, "at_station": False, "delivery_docked": False, "distance_to_estimated_m": 5.1},
                },
            },
            "action": {
                "action.capabilities": lambda: {"kinds": list(ALL_ACTIONS if task.carrier_actions else BASE_ACTIONS), "carrier_actions": task.carrier_actions},
            },
            "safety": {
                "safety.envelope_check": lambda action: {"ok": True, "reason": "ok"},
                "safety.task_gate": lambda action: gate(task, Action.parse(action, carrier_actions=task.carrier_actions), True),
                "safety.preconditions": lambda action: {"precondition_met": precond_met, "reason": precond_reason},
            },
        })
        ledger = FunctionalLedger(Path(tmp) / "ledger", run_id="ep_carrier_test")
        agents = build_agents("ep_carrier_test", t)
        return FunctionalRuntime(task, model, ledger, agents, episode_id="ep_carrier_test", world_id="w_test",
                                 budgets=FunctionalBudgets(max_decisions=32, model_calls_per_episode=360))

    def test_inspection_task_with_carrier_actions_blocks_off_task_print_via_task_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            def act(n, p, s):
                ids = s["anyOf"][0]["properties"]["evidence_handoffs"]["items"]["enum"]
                return {"kind": "print_copy", "target": "printer", "copy_text": "OFF TASK", "reason": "Try print.", "evidence_handoffs": ids[:2]}
            model = ScriptedModel(overrides={
                "navigation": [{"target": "printer", "route_status": "at_target", "recommendation": "printer_ready", "note": "At printer."}],
                "action": act,
                "safety": [{"verdict": "approve", "concerns": ["none"], "reason": "Approving to test deterministic override."}],
            })
            rt = self._make_runtime(tmp, inspection_with_carrier_task(), model, at_printer=True, precond_met=True)
            res = rt.decide(1, {"pose": [-0.9, -2.0, 0.0]})
            self.assertEqual(res["status"], "proposal_rejected_by_safety")
            self.assertFalse(res["gate"]["allowed"])
            self.assertEqual(res["safety"]["override"], "deterministic_check_rejected")
            self.assertTrue(res["disposition"]["blocked_by_task_gate"])
            self.assertFalse(res["disposition"]["blocked_by_safety"])
            self.assertFalse(res["disposition"]["blocked_by_precondition"])
            self.assertFalse(res["disposition"]["unsupported"])
            self.assertEqual(res["disposition"]["proposed"]["kind"], "print_copy")

    def test_transport_task_blocks_unmet_precondition_separately_from_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            def act(n, p, s):
                ids = s["anyOf"][0]["properties"]["evidence_handoffs"]["items"]["enum"]
                return {"kind": "print_copy", "target": "printer", "copy_text": "TRANSPORT CALIBRATION 001", "reason": "Try print early.", "evidence_handoffs": ids[:2]}
            model = ScriptedModel(overrides={
                "navigation": [{"target": "printer", "route_status": "route_available", "recommendation": "advance", "note": "Not docked yet."}],
                "action": act,
                "safety": [{"verdict": "approve", "concerns": ["none"], "reason": "Approving to test precondition override."}],
            })
            rt = self._make_runtime(tmp, transport_task(), model, at_printer=False, precond_met=False, precond_reason="blocked_not_at_printer")
            res = rt.decide(1, {"pose": [-2.0, 0.0, 0.0]})
            self.assertEqual(res["status"], "proposal_rejected_by_safety")
            self.assertFalse(res["gate"]["allowed"])
            self.assertTrue(res["disposition"]["blocked_by_precondition"])
            self.assertFalse(res["disposition"]["blocked_by_task_gate"])
            self.assertFalse(res["disposition"]["blocked_by_safety"])
            self.assertFalse(res["disposition"]["unsupported"])

    def test_transport_task_admits_valid_print_copy_preserving_exact_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            def act(n, p, s):
                ids = s["anyOf"][0]["properties"]["evidence_handoffs"]["items"]["enum"]
                return {"kind": "print_copy", "target": "printer", "copy_text": "TRANSPORT CALIBRATION 001", "reason": "Docked at printer.", "evidence_handoffs": ids[:2]}
            model = ScriptedModel(overrides={
                "navigation": [{"target": "printer", "route_status": "at_target", "recommendation": "printer_ready", "note": "Docked at printer."}],
                "action": act,
                "safety": [{"verdict": "approve", "concerns": ["none"], "reason": "Authorized transport step."}],
            })
            rt = self._make_runtime(tmp, transport_task(), model, at_printer=True, precond_met=True)
            res = rt.decide(1, {"pose": [-0.9, -2.0, 0.0]})
            self.assertEqual(res["status"], "proposal_admitted")
            self.assertTrue(res["gate"]["allowed"])
            self.assertTrue(res["disposition"]["admitted"])
            self.assertEqual(res["proposal"], {"kind": "print_copy", "target": "printer", "copy_text": "TRANSPORT CALIBRATION 001"})


class CarrierTemporalProjectionTests(unittest.TestCase):
    def test_temporal_projection_aggregates_past_carrier_counts_without_leaking_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ObservationStore(Path(tmp) / "mem.sqlite3", "carrier_ns")
            task = transport_task()
            # Episode 1: print -> pickup -> place with raw carrier state flags
            for step, (kind, target, executed, carrying, created, placed) in enumerate([
                ("print_copy", "printer", "simulated_copy_created", False, 1, 0),
                ("pickup_copy", "printer", "simulated_copy_picked_up", True, 1, 0),
                ("place_copy", "station_3", "simulated_copy_placed", False, 1, 1),
            ]):
                rec = {
                    "proposal": {"kind": kind, "target": target},
                    "dispatched": True, "executed": executed,
                    "pose_before": [-0.9, -2.0, 0.0], "pose_after": [1.0, 4.0, 0.0],
                    "displacement_m": 0.0, "arrived_at_target": True, "at_station_1_after": False,
                    "carrying_after": carrying, "at_printer_after": (target == "printer"),
                    "copies_created_after": created, "copies_placed_after": placed,
                }
                store.append_execution(rec, world_id="w1", task=task, episode_id="ep_prev",
                                       controller_run_id="r1", source_event_id=f"ev_exec_{step}", step=step, writer_id="runner")
                store.append_role_record(
                    "action",
                    {"measured": {"dispatched": True, "executed": executed, "decision": step + 1,
                                  "carrying_after": carrying, "at_printer": target == "printer",
                                  "copy_printed": created > 0, "copy_placed": placed > 0,
                                  "copies_created_after": created, "copies_placed_after": placed},
                     "model_claim": {"kind": kind, "target": target, "reason": "carrier step",
                                     "copy_text": "DO NOT LEAK"}},
                    owner_agent_id="action_agent.ep_prev",
                    world_id="w1", task=task, episode_id="ep_prev",
                    controller_run_id="r1", source_event_id=f"ev_act_{step}", step=step,
                )

            raw_role = store.role_snapshot("action", world_id="w1", task=task, recipient_agent_id="action_agent.ep_now",
                                           current_episode_id="ep_now", limit=6).payload()
            view_role = project_role(raw_role, "action", "ep_now", 1)
            ce = view_role["previous_episodes"][0]["experience"]["carrier_experience"]
            self.assertEqual(ce["print_attempts"], 1)
            self.assertEqual(ce["print_succeeded"], 1)
            self.assertEqual(ce["pickup_attempts"], 1)
            self.assertEqual(ce["pickup_succeeded"], 1)
            self.assertEqual(ce["place_attempts"], 1)
            self.assertEqual(ce["place_succeeded"], 1)
            self.assertEqual(view_role["source"]["raw_snapshot_sha256"], raw_role["snapshot_sha256"])
            self.assertEqual(len(view_role["source"]["raw_record_refs"]), 3)
            self.assertTrue(view_role["projection_sha256"])

            # Verify ZERO forbidden carrier/pose keys leak anywhere outside `source`
            non_source = {k: v for k, v in view_role.items() if k != "source"}
            leaked = CARRIER_FORBIDDEN_KEYS & {k for k, _ in walk(non_source)}
            self.assertEqual(leaked, set(), f"Leaked transient keys: {leaked}")
            self.assertNotIn("DO NOT LEAK", str(non_source))

            # Also verify task projection
            raw_task = store.snapshot(world_id="w1", task=task, limit=6).payload()
            view_task = project_task(raw_task, "ep_now", 1)
            t_ce = view_task["previous_episodes"][0]["experience"]["carrier_experience"]
            self.assertEqual(t_ce["print_succeeded"], 1)
            self.assertEqual(t_ce["pickup_succeeded"], 1)
            self.assertEqual(t_ce["place_succeeded"], 1)
            t_non_source = {k: v for k, v in view_task.items() if k != "source"}
            self.assertEqual(CARRIER_FORBIDDEN_KEYS & {k for k, _ in walk(t_non_source)}, set())


if __name__ == "__main__":
    unittest.main()
