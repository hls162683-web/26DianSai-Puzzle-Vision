from piece_vision.runtime.planning_diagnostics import (
    FixedPlanDiagnosticsStore,
)


def record(number):
    return {
        "captured_at": f"2026-07-31T18:00:0{number}+08:00",
        "frame_id": number,
        "camera_origin_yellow_mm": [-35.0, 91.0],
        "a4_corners_px": [[1.0, 2.0]] * 4,
        "plans": [
            {
                "slot": 1,
                "template_id": 1,
                "instance_id": 1,
                "pick_grip_mm": [50.0, 40.0],
                "place_grip_mm": [200.0, 150.0],
                "delta_theta_deg": 10.0,
                "fit_rms_mm": 0.1,
            }
        ],
    }


def test_store_keeps_last_five_in_memory_and_reloads_them(tmp_path):
    path = tmp_path / "logs" / "fixed_plan_diagnostics.jsonl"
    store = FixedPlanDiagnosticsStore(path)

    for number in range(1, 7):
        store.append(record(number))

    assert [item["frame_id"] for item in store.recent()] == [2, 3, 4, 5, 6]
    assert path.read_text(encoding="utf-8").count("\n") == 6

    reloaded = FixedPlanDiagnosticsStore(path)
    assert [item["frame_id"] for item in reloaded.recent()] == [2, 3, 4, 5, 6]
