import json
from pathlib import Path

import pytest

from piece_vision.metric_types import FixedTemplatePoseCorrection
from piece_vision.runtime.runtime_tuning import (
    RevisionConflictError,
    RuntimeTuningStore,
)


def correction(
    template_id,
    xy=(0.0, 0.0),
    theta=0.0,
    pick_xy=(0.0, 0.0),
):
    return FixedTemplatePoseCorrection(
        template_id=template_id,
        translation_xy_mm=xy,
        theta_deg=theta,
        pick_translation_xy_mm=pick_xy,
    )


def valid_corrections():
    return (
        correction(1),
        correction(2, (-2.0, -2.0)),
        correction(3, (-2.0, 0.0)),
        correction(4, (0.0, 0.0), -2.0),
    )


def write_config(tmp_path: Path, corrections=None) -> Path:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    path = config_dir / "runtime_v1.json"
    payload = {
        "control_frame": {
            "yellow_origin_x_a4_mm": 148.5,
            "magnet_home_yellow_mm": [12.0, 80.0],
        },
        "fixed_puzzle": {
            "target_origin_xy_mm": [252.75, 55.0],
            "template_pose_corrections": corrections or [],
        },
        "unrelated": {"keep": [1, 2, 3]},
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def payload(corrections):
    return [
        {
            "template_id": item.template_id,
            "translation_xy_mm": list(item.translation_xy_mm),
            "theta_deg": item.theta_deg,
            "pick_translation_xy_mm": list(
                item.pick_translation_xy_mm
            ),
        }
        for item in corrections
    ]


def test_store_normalizes_missing_initial_templates_in_id_order(tmp_path):
    store = RuntimeTuningStore(
        config_path=write_config(tmp_path),
        initial_corrections=(),
    )

    snapshot = store.snapshot()

    assert snapshot.revision == 0
    assert snapshot.saved_at is None
    assert [item.template_id for item in snapshot.corrections] == [1, 2, 3, 4]
    assert all(
        item.translation_xy_mm == (0.0, 0.0)
        and item.theta_deg == 0.0
        and item.pick_translation_xy_mm == (0.0, 0.0)
        for item in snapshot.corrections
    )


@pytest.mark.parametrize(
    ("corrections", "reason"),
    [
        ((correction(1), correction(2), correction(3)), "template_ids"),
        (
            (
                correction(1),
                correction(2),
                correction(3),
                correction(3),
            ),
            "template_ids",
        ),
        (
            (
                correction(1, (20.1, 0.0)),
                correction(2),
                correction(3),
                correction(4),
            ),
            "translation",
        ),
        (
            (
                correction(1, (0.0, -20.1)),
                correction(2),
                correction(3),
                correction(4),
            ),
            "translation",
        ),
        (
            (
                correction(1, theta=15.1),
                correction(2),
                correction(3),
                correction(4),
            ),
            "theta",
        ),
        (
            (
                correction(1, pick_xy=(20.1, 0.0)),
                correction(2),
                correction(3),
                correction(4),
            ),
            "pick_translation",
        ),
    ],
)
def test_update_rejects_invalid_template_set_or_range(
    tmp_path,
    corrections,
    reason,
):
    store = RuntimeTuningStore(
        config_path=write_config(tmp_path),
        initial_corrections=valid_corrections(),
    )

    with pytest.raises(ValueError, match=reason):
        store.update_template_corrections(
            corrections,
            expected_revision=0,
        )

    assert store.snapshot().revision == 0


def test_successful_update_changes_only_corrections_and_writes_trace(tmp_path):
    initial = valid_corrections()
    config_path = write_config(tmp_path, payload(initial))
    original_bytes = config_path.read_bytes()
    original = json.loads(original_bytes)
    store = RuntimeTuningStore(
        config_path=config_path,
        initial_corrections=initial,
    )
    updated = (
        correction(1, pick_xy=(1.0, -0.5)),
        correction(2, (-2.0, 1.0)),
        correction(3, (-2.0, 0.0)),
        correction(4, (-1.0, 0.0), -2.0),
    )

    snapshot = store.update_template_corrections(
        updated,
        expected_revision=0,
    )

    assert snapshot.revision == 1
    assert snapshot.saved_at is not None
    assert snapshot.warning is None
    assert snapshot.corrections == updated
    persisted = json.loads(config_path.read_text(encoding="utf-8"))
    assert persisted["fixed_puzzle"]["template_pose_corrections"] == payload(
        updated
    )
    persisted["fixed_puzzle"]["template_pose_corrections"] = original[
        "fixed_puzzle"
    ]["template_pose_corrections"]
    assert persisted == original
    backups = list(
        (tmp_path / ".codex-backups" / "runtime-tuning").glob(
            "*-runtime_v1.json"
        )
    )
    assert len(backups) == 1
    assert backups[0].read_bytes() == original_bytes
    audit_lines = (
        tmp_path / "logs" / "runtime_config_changes.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(audit_lines) == 1
    audit = json.loads(audit_lines[0])
    assert audit["source"] == "web_dashboard"
    assert audit["old_revision"] == 0
    assert audit["new_revision"] == 1
    assert audit["old_corrections"] == payload(initial)
    assert audit["new_corrections"] == payload(updated)
    assert Path(audit["backup_path"]) == backups[0]


def test_revision_conflict_does_not_write_or_publish(tmp_path):
    config_path = write_config(tmp_path, payload(valid_corrections()))
    store = RuntimeTuningStore(
        config_path=config_path,
        initial_corrections=valid_corrections(),
    )
    store.update_template_corrections(
        valid_corrections(),
        expected_revision=0,
    )
    before_snapshot = store.snapshot()
    before_bytes = config_path.read_bytes()

    with pytest.raises(RevisionConflictError, match="revision_conflict"):
        store.update_template_corrections(
            valid_corrections(),
            expected_revision=0,
        )

    assert store.snapshot() == before_snapshot
    assert config_path.read_bytes() == before_bytes


def test_atomic_replace_failure_keeps_old_memory_and_file(
    tmp_path,
    monkeypatch,
):
    config_path = write_config(tmp_path, payload(valid_corrections()))
    before_bytes = config_path.read_bytes()
    store = RuntimeTuningStore(
        config_path=config_path,
        initial_corrections=valid_corrections(),
    )

    def fail_replace(source, target):
        raise OSError("synthetic_replace_failure")

    monkeypatch.setattr(
        "piece_vision.runtime.runtime_tuning.os.replace",
        fail_replace,
    )

    with pytest.raises(OSError, match="synthetic_replace_failure"):
        store.update_template_corrections(
            (
                correction(1),
                correction(2, (-2.0, 1.0)),
                correction(3, (-2.0, 0.0)),
                correction(4, (-1.0, 0.0), -2.0),
            ),
            expected_revision=0,
        )

    assert store.snapshot().revision == 0
    assert config_path.read_bytes() == before_bytes
    assert not list(config_path.parent.glob(".runtime_v1.json.*.tmp"))


def test_directory_fsync_failure_after_replace_publishes_new_snapshot_warning(
    tmp_path,
    monkeypatch,
):
    config_path = write_config(tmp_path, payload(valid_corrections()))
    store = RuntimeTuningStore(
        config_path=config_path,
        initial_corrections=valid_corrections(),
    )
    updated = (
        correction(1),
        correction(2, (-2.0, 1.0)),
        correction(3, (-2.0, 0.0)),
        correction(4, (-1.0, 0.0), -2.0),
    )
    real_fsync = __import__("os").fsync
    calls = 0

    def fail_directory_fsync(file_descriptor):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("synthetic_directory_fsync_failure")
        return real_fsync(file_descriptor)

    monkeypatch.setattr(
        "piece_vision.runtime.runtime_tuning.os.fsync",
        fail_directory_fsync,
    )

    snapshot = store.update_template_corrections(
        updated,
        expected_revision=0,
    )

    assert snapshot.revision == 1
    assert snapshot.corrections == updated
    assert snapshot.warning == "config_directory_fsync_failed"
    persisted = json.loads(config_path.read_text(encoding="utf-8"))
    assert persisted["fixed_puzzle"]["template_pose_corrections"] == payload(
        updated
    )


def test_audit_directory_preparation_failure_does_not_replace_config(
    tmp_path,
    monkeypatch,
):
    config_path = write_config(tmp_path, payload(valid_corrections()))
    before_bytes = config_path.read_bytes()
    store = RuntimeTuningStore(
        config_path=config_path,
        initial_corrections=valid_corrections(),
    )
    real_mkdir = Path.mkdir

    def fail_logs_mkdir(path, *args, **kwargs):
        if path.name == "logs":
            raise OSError("synthetic_audit_prepare_failure")
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_logs_mkdir)

    with pytest.raises(OSError, match="synthetic_audit_prepare_failure"):
        store.update_template_corrections(
            (
                correction(1),
                correction(2, (-2.0, 1.0)),
                correction(3, (-2.0, 0.0)),
                correction(4, (-1.0, 0.0), -2.0),
            ),
            expected_revision=0,
        )

    assert store.snapshot().revision == 0
    assert config_path.read_bytes() == before_bytes
    assert not (
        tmp_path / ".codex-backups" / "runtime-tuning"
    ).exists()
