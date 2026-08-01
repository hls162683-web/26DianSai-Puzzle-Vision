import json

import numpy as np

from piece_vision.metric_types import FixedTemplatePoseCorrection
from piece_vision.runtime.board_frame import ControlMovePlan
from piece_vision.runtime.camera_stream import FrameSnapshot
from piece_vision.runtime.official_task_monitor import (
    ActionExecutionDiagnostic,
    OfficialTaskMonitor,
)
from piece_vision.runtime.preview_controller import (
    PreviewPhase,
    PreviewSnapshot,
)
from piece_vision.runtime.protocol import PuzzleMode
from piece_vision.runtime.protocol import CommandCode
from piece_vision.runtime.puzzle_session import PuzzleSession
from piece_vision.runtime.runtime_config import WebSettings
from piece_vision.runtime.runtime_tuning import RuntimeTuningStore
from piece_vision.runtime.planning_diagnostics import FixedPlanDiagnosticsStore
from piece_vision.runtime.web_dashboard import create_dashboard_app


class FakePreview:
    def __init__(self):
        self.requested = []
        self.lock_calls = 0
        self.unlock_calls = 0
        self.locked = False
        self.current = PreviewSnapshot(
            generation=7,
            mode=PuzzleMode.FIXED_FOUR,
            phase=PreviewPhase.SUCCESS,
            detection_frame=np.full(
                (480, 640, 3),
                (20, 80, 160),
                dtype=np.uint8,
            ),
            solution_frame=np.full(
                (630, 891, 3),
                (30, 90, 180),
                dtype=np.uint8,
            ),
            control_plans=(
                ControlMovePlan(
                    instance_id=4,
                    template_id=2,
                    pick_delta_mm=(-60.25, -90.0),
                    place_delta_mm=(70.0, -70.5),
                    delta_theta_deg=-160.0,
                ),
            ),
        )

    def request_mode(self, mode):
        self.requested.append(mode)

    def snapshot(self):
        return self.current

    def lock_current_registration(self):
        self.lock_calls += 1
        self.locked = True
        return {
            "success": True,
            "confidence": 0.91,
            "failure_reason": None,
            "diagnostics": {"registration_source": "manual_lock"},
        }

    def lock_manual_registration(self, corners_px, yellow_line_px=None):
        self.manual_corners = corners_px
        self.manual_yellow_line = yellow_line_px
        self.locked = True
        return {
            "success": True,
            "confidence": 1.0,
            "failure_reason": None,
            "diagnostics": {"registration_source": "manual_corners_lock"},
        }

    def unlock_registration(self):
        self.unlock_calls += 1
        self.locked = False
        return {"success": True}

    def registration_lock_status(self):
        return {
            "locked": self.locked,
            "confidence": 0.91 if self.locked else None,
        }


class FakeFrameSource:
    def __init__(self):
        self.calls = 0
        self.frame = np.full((480, 640, 3), (12, 45, 90), dtype=np.uint8)

    def latest(self, copy_frame=True):
        self.calls += 1
        return FrameSnapshot(
            frame=self.frame.copy() if copy_frame else self.frame,
            frame_id=self.calls,
            captured_monotonic_s=123.0,
        )


def make_client(
    *,
    official_monitor=None,
    live_frame_source=None,
    on_idle_requested=None,
    runtime_tuning_store=None,
    planning_diagnostics_store=None,
):
    preview = FakePreview()
    app = create_dashboard_app(
        preview,
        WebSettings(jpeg_quality=70),
        official_monitor=official_monitor,
        live_frame_source=live_frame_source,
        on_idle_requested=on_idle_requested,
        runtime_tuning_store=runtime_tuning_store,
        planning_diagnostics_store=planning_diagnostics_store,
    )
    app.config.update(TESTING=True)
    return preview, app.test_client()


def test_status_exposes_recent_fixed_plan_diagnostics(tmp_path):
    store = FixedPlanDiagnosticsStore(tmp_path / "fixed.jsonl")
    store.append(
        {
            "captured_at": "2026-07-31T18:00:00+08:00",
            "frame_id": 42,
            "camera_origin_yellow_mm": [-35.0, 91.0],
            "a4_corners_px": [[1.0, 2.0]] * 4,
            "plans": [{"slot": 1, "template_id": 1}],
        }
    )

    _, client = make_client(planning_diagnostics_store=store)

    payload = client.get("/api/status").get_json()

    assert payload["fixed_plan_diagnostics"] == [
        {
            "captured_at": "2026-07-31T18:00:00+08:00",
            "frame_id": 42,
            "camera_origin_yellow_mm": [-35.0, 91.0],
            "a4_corners_px": [[1.0, 2.0]] * 4,
            "plans": [{"slot": 1, "template_id": 1}],
        }
    ]


def test_registration_lock_api_updates_shared_preview_state():
    preview, client = make_client()

    locked = client.post("/api/registration/lock")
    status = client.get("/api/status").get_json()
    unlocked = client.post("/api/registration/unlock")

    assert locked.status_code == 200
    assert locked.get_json()["success"] is True
    assert locked.get_json()["confidence"] == 0.91
    assert status["registration_lock"]["locked"] is True
    assert preview.lock_calls == 1
    assert unlocked.status_code == 200
    assert unlocked.get_json()["success"] is True
    assert preview.unlock_calls == 1


def test_manual_registration_corners_api_updates_shared_preview_state():
    preview, client = make_client()
    corners = [[148, 81], [610, 81], [610, 415], [148, 415]]
    yellow = [[380, 90], [370, 410]]

    response = client.post(
        "/api/registration/lock-corners",
        json={"corners_px": corners, "yellow_line_px": yellow},
    )
    status = client.get("/api/status").get_json()

    assert response.status_code == 200
    assert response.get_json()["success"] is True
    assert preview.manual_corners == corners
    assert preview.manual_yellow_line == yellow
    assert status["registration_lock"]["locked"] is True


def make_tuning_store(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "runtime_v1.json"
    config_path.write_text(
        json.dumps(
            {
                "fixed_puzzle": {
                    "template_pose_corrections": [
                        {
                            "template_id": 1,
                            "translation_xy_mm": [0.0, 0.0],
                            "theta_deg": 0.0,
                        },
                        {
                            "template_id": 2,
                            "translation_xy_mm": [-2.0, -2.0],
                            "theta_deg": 0.0,
                        },
                        {
                            "template_id": 3,
                            "translation_xy_mm": [-2.0, 0.0],
                            "theta_deg": 0.0,
                        },
                        {
                            "template_id": 4,
                            "translation_xy_mm": [0.0, 0.0],
                            "theta_deg": -2.0,
                        },
                    ]
                },
                "preserved": {"value": 42},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return RuntimeTuningStore(
        config_path=config_path,
        initial_corrections=(
            FixedTemplatePoseCorrection(1),
            FixedTemplatePoseCorrection(2, (-2.0, -2.0), 0.0),
            FixedTemplatePoseCorrection(3, (-2.0, 0.0), 0.0),
            FixedTemplatePoseCorrection(4, (0.0, 0.0), -2.0),
        ),
    )


def tuning_payload(
    expected_revision=0,
    pick_translation_xy_mm=(0.0, 0.0),
):
    return {
        "expected_revision": expected_revision,
        "corrections": [
            {
                "template_id": 1,
                "translation_xy_mm": [0.0, 0.0],
                "theta_deg": 0.0,
                "pick_translation_xy_mm": list(
                    pick_translation_xy_mm
                ),
            },
            {
                "template_id": 2,
                "translation_xy_mm": [-2.0, 1.0],
                "theta_deg": 0.0,
                "pick_translation_xy_mm": [0.0, 0.0],
            },
            {
                "template_id": 3,
                "translation_xy_mm": [-2.0, 0.0],
                "theta_deg": 0.0,
                "pick_translation_xy_mm": [0.0, 0.0],
            },
            {
                "template_id": 4,
                "translation_xy_mm": [-1.0, 0.0],
                "theta_deg": -2.0,
                "pick_translation_xy_mm": [0.0, 0.0],
            },
        ],
    }


def test_index_is_an_algorithm_monitor_not_a_uart_debug_console():
    _, client = make_client()

    response = client.get("/")
    page = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "识别结果" in page
    assert "拼图解析" in page
    assert "抓取矢量" in page
    assert "识别片 ID" in page
    assert "模板 ID" in page
    assert "实时相机" in page
    assert "不重新求解" in page
    assert "最近收发帧" not in page


def test_index_explains_template_correction_direction_and_activation():
    _, client = make_client()

    page = client.get("/").get_data(as_text=True)

    assert "固定四片模板补偿" in page
    assert "X 正=向右" in page
    assert "Y 正=向下" in page
    assert "Pick X/Y 仅影响 0x11/21/31/41" in page
    assert "Place X/Y 仅影响 0x12/22/32/42" in page
    assert "θ 随 Pick 指令发送" in page
    assert "下一次 0x01" in page
    assert "保存并应用到下一轮" in page
    assert '<button id="save-template-corrections" disabled>' in page
    assert page.count('<tr data-template-id="') == 4
    assert page.count('class="tuning-input tune-pick-x"') == 4
    assert page.count('class="tuning-input tune-place-x"') == 4
    assert "/api/template-corrections" in page


def test_index_disables_caching_and_omits_landing_verification():
    _, client = make_client()

    response = client.get("/")
    page = response.get_data(as_text=True)

    assert response.headers["Cache-Control"] == "no-store"
    assert "实际落点验证" not in page
    assert "verify-landing" not in page
    assert "landing_verification" not in page


def test_template_correction_get_returns_ordered_snapshot_and_limits(
    tmp_path,
):
    store = make_tuning_store(tmp_path)
    _, client = make_client(runtime_tuning_store=store)

    response = client.get("/api/template-corrections")
    result = response.get_json()

    assert response.status_code == 200
    assert result["revision"] == 0
    assert result["saved_at"] is None
    assert result["effective_policy"] == "next_fixed_plan"
    assert result["limits"] == {
        "translation_min_mm": -20.0,
        "translation_max_mm": 20.0,
        "theta_min_deg": -15.0,
        "theta_max_deg": 15.0,
    }
    assert [item["template_id"] for item in result["corrections"]] == [
        1,
        2,
        3,
        4,
    ]
    assert result["corrections"][0]["pick_translation_xy_mm"] == [
        0.0,
        0.0,
    ]


def test_template_correction_put_persists_and_returns_new_revision(
    tmp_path,
):
    store = make_tuning_store(tmp_path)
    _, client = make_client(runtime_tuning_store=store)

    response = client.put(
        "/api/template-corrections",
        json=tuning_payload(pick_translation_xy_mm=(1.0, -0.5)),
    )
    result = response.get_json()

    assert response.status_code == 200
    assert result["revision"] == 1
    assert result["message"] == "saved_for_next_fixed_plan"
    assert result["corrections"][1]["translation_xy_mm"] == [-2.0, 1.0]
    assert result["corrections"][3]["translation_xy_mm"] == [-1.0, 0.0]
    assert result["corrections"][0]["pick_translation_xy_mm"] == [
        1.0,
        -0.5,
    ]


def test_template_correction_put_rejects_bad_payload_and_stale_revision(
    tmp_path,
):
    store = make_tuning_store(tmp_path)
    _, client = make_client(runtime_tuning_store=store)

    malformed = tuning_payload()
    malformed["corrections"] = malformed["corrections"][:3]
    invalid_response = client.put(
        "/api/template-corrections",
        json=malformed,
    )
    first = client.put(
        "/api/template-corrections",
        json=tuning_payload(),
    )
    stale = client.put(
        "/api/template-corrections",
        json=tuning_payload(expected_revision=0),
    )

    assert invalid_response.status_code == 400
    assert invalid_response.get_json()["error"]
    assert first.status_code == 200
    assert stale.status_code == 409
    assert stale.get_json()["error"] == "revision_conflict"


def test_template_correction_put_reports_persistence_failure(
    tmp_path,
    monkeypatch,
):
    store = make_tuning_store(tmp_path)
    _, client = make_client(runtime_tuning_store=store)

    def fail_write(payload):
        raise OSError("synthetic_write_failure")

    monkeypatch.setattr(store, "_atomic_write_config", fail_write)

    response = client.put(
        "/api/template-corrections",
        json=tuning_payload(),
    )

    assert response.status_code == 500
    assert response.get_json()["error"] == "runtime_config_write_failed"
    assert store.snapshot().revision == 0


def test_template_correction_api_is_unavailable_without_store():
    _, client = make_client()

    assert client.get("/api/template-corrections").status_code == 404
    assert client.put(
        "/api/template-corrections",
        json=tuning_payload(),
    ).status_code == 404


def test_mode_endpoint_maps_all_local_preview_modes():
    preview, client = make_client()

    for raw_mode, expected in (
        ("01", PuzzleMode.FIXED_FOUR),
        ("02", PuzzleMode.UNKNOWN_WHITE),
        ("03", PuzzleMode.UNKNOWN_POKER),
        ("00", None),
    ):
        response = client.post("/api/mode", json={"mode": raw_mode})
        assert response.status_code == 202
        assert preview.requested[-1] is expected


def test_idle_mode_invokes_runtime_reset_without_affecting_other_modes():
    idle_requests = []
    preview, client = make_client(
        on_idle_requested=lambda: idle_requests.append("idle")
    )

    fixed = client.post("/api/mode", json={"mode": "01"})
    idle = client.post("/api/mode", json={"mode": "00"})

    assert fixed.status_code == 202
    assert idle.status_code == 202
    assert preview.requested == [PuzzleMode.FIXED_FOUR, None]
    assert idle_requests == ["idle"]


def test_landing_verification_endpoint_is_not_available():
    _, client = make_client()

    assert client.post("/api/verify-landing").status_code == 404


def test_mode_endpoint_rejects_unknown_or_non_json_input():
    preview, client = make_client()

    assert client.post("/api/mode", json={"mode": "04"}).status_code == 400
    assert client.post(
        "/api/mode",
        data="mode=01",
        content_type="text/plain",
    ).status_code == 400
    assert preview.requested == []


def test_status_exposes_only_monitor_data_and_motion_vectors():
    _, client = make_client()

    response = client.get("/api/status")
    payload = response.get_json()

    assert response.status_code == 200
    assert set(payload) == {
        "generation",
        "phase",
        "mode",
        "plans",
        "has_detection",
        "has_solution",
        "failure_reason",
        "registration_diagnostics",
        "registration_lock",
        "solver_diagnostics",
        "source",
        "active_slot",
        "active_action",
            "last_command",
            "action_localization",
            "action_history",
            "fixed_plan_diagnostics",
    }
    assert payload["generation"] == 7
    assert payload["phase"] == "success"
    assert payload["mode"] == "01"
    assert payload["has_detection"] is True
    assert payload["has_solution"] is True
    assert payload["failure_reason"] is None
    assert payload["registration_diagnostics"] is None
    assert payload["solver_diagnostics"] is None
    assert payload["source"] == "preview"
    assert payload["active_slot"] is None
    assert payload["active_action"] is None
    assert payload["last_command"] is None
    assert payload["action_localization"] is None
    assert payload["action_history"] == []
    assert payload["plans"] == [
        {
            "slot": 1,
            "instance_id": 4,
            "template_id": 2,
            "pick_dx_mm": -60.25,
            "pick_dy_mm": -90.0,
            "place_dx_mm": 70.0,
            "place_dy_mm": -70.5,
            "delta_theta_deg": -160.0,
        }
    ]


def test_status_exposes_public_failure_and_solver_diagnostics():
    preview, client = make_client()
    preview.current = PreviewSnapshot(
        generation=9,
        mode=PuzzleMode.UNKNOWN_POKER,
        phase=PreviewPhase.NOT_READY,
        detection_frame=None,
        solution_frame=None,
        control_plans=(),
        failure_reason="rectangular_fallback_low_confidence",
        registration_diagnostics={
            "failure_reason": "paper_edges_not_found",
            "raw_corners_px": np.array([[1.0, 2.0], [3.0, 4.0]]),
        },
        solver_diagnostics=FixedTemplatePoseCorrection(1),
    )

    payload = client.get("/api/status").get_json()

    assert payload["phase"] == "not_ready"
    assert payload["failure_reason"] == "rectangular_fallback_low_confidence"
    assert payload["registration_diagnostics"] == {
        "failure_reason": "paper_edges_not_found",
        "raw_corners_px": [[1.0, 2.0], [3.0, 4.0]],
    }
    assert payload["solver_diagnostics"]["template_id"] == 1


def test_detection_and_solution_endpoints_return_jpeg_images():
    _, client = make_client()

    detection = client.get("/image/detection.jpg")
    solution = client.get("/image/solution.jpg")

    assert detection.status_code == 200
    assert detection.mimetype == "image/jpeg"
    assert detection.data.startswith(b"\xff\xd8")
    assert solution.status_code == 200
    assert solution.mimetype == "image/jpeg"
    assert solution.data.startswith(b"\xff\xd8")


def test_image_endpoint_returns_404_when_result_is_unavailable():
    preview, client = make_client()
    preview.current = PreviewSnapshot(
        generation=8,
        mode=None,
        phase=PreviewPhase.IDLE,
        detection_frame=None,
        solution_frame=None,
        control_plans=(),
    )

    assert client.get("/image/detection.jpg").status_code == 404
    assert client.get("/image/solution.jpg").status_code == 404


def test_uart_task_overrides_preview_with_frozen_plan_and_active_command():
    monitor = OfficialTaskMonitor()
    monitor.begin(PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_WHITE)
    monitor.publish_plan(
        detection_frame=np.full((480, 640, 3), 111, dtype=np.uint8),
        solution_frame=np.full((420, 594, 3), 122, dtype=np.uint8),
        control_plans=(
            ControlMovePlan(
                instance_id=1,
                template_id=1,
                pick_delta_mm=(-10.0, 20.0),
                place_delta_mm=(30.0, 40.0),
                delta_theta_deg=50.0,
            ),
        ),
    )
    session = PuzzleSession()
    session.request_mode(PuzzleMode.UNKNOWN_WHITE, PuzzleMode.UNKNOWN_WHITE)
    session.install_plans(monitor.snapshot().control_plans)
    session.handle_action(CommandCode.PICK_1)
    monitor.update_session(session.snapshot())
    monitor.publish_action_diagnostic(
        ActionExecutionDiagnostic(
            method="dynamic",
            command=CommandCode.PICK_1,
            frame_id=19,
            translation_px=(5.0, -2.0),
            camera_origin_yellow_mm=(-3.0, 100.0),
            sent_delta_mm=(-7.0, 8.0),
            elapsed_ms=14.0,
            failure_reason=None,
        )
    )
    _, client = make_client(official_monitor=monitor)

    payload = client.get("/api/status").get_json()

    assert payload["source"] == "uart"
    assert payload["generation"] == 1
    assert payload["phase"] == "executing"
    assert payload["mode"] == "02"
    assert payload["active_slot"] == 1
    assert payload["active_action"] == "pick"
    assert payload["last_command"] == "0x11"
    assert payload["plans"][0]["pick_dx_mm"] == -10.0
    assert payload["action_localization"] == {
        "method": "dynamic",
        "command": "0x11",
        "frame_id": 19,
        "translation_px": [5.0, -2.0],
        "camera_origin_yellow_mm": [-3.0, 100.0],
        "sent_delta_mm": [-7.0, 8.0],
        "elapsed_ms": 14.0,
        "reason": None,
    }


def test_live_stream_is_jpeg_multipart_and_does_not_change_frozen_result():
    monitor = OfficialTaskMonitor()
    monitor.begin(PuzzleMode.FIXED_FOUR, PuzzleMode.FIXED_FOUR)
    monitor.publish_plan(
        detection_frame=np.full((480, 640, 3), 33, dtype=np.uint8),
        solution_frame=np.full((420, 594, 3), 44, dtype=np.uint8),
        control_plans=(
            ControlMovePlan(
                instance_id=1,
                template_id=1,
                pick_delta_mm=(1.0, 2.0),
                place_delta_mm=(3.0, 4.0),
                delta_theta_deg=5.0,
            ),
        ),
    )
    frame_source = FakeFrameSource()
    _, client = make_client(
        official_monitor=monitor,
        live_frame_source=frame_source,
    )
    before = monitor.snapshot()

    response = client.get("/stream/live.mjpg", buffered=False)
    first_chunk = next(response.response)
    response.close()

    assert response.status_code == 200
    assert response.mimetype == "multipart/x-mixed-replace"
    assert b"Content-Type: image/jpeg" in first_chunk
    assert b"\xff\xd8" in first_chunk
    after = monitor.snapshot()
    assert after.generation == before.generation
    assert after.control_plans == before.control_plans
    assert np.array_equal(after.detection_frame, before.detection_frame)


def test_live_stream_returns_404_without_a_frame_source():
    _, client = make_client()

    assert client.get("/stream/live.mjpg").status_code == 404
