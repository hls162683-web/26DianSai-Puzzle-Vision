# Runtime Template Hot Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a safe web panel that atomically persists four fixed-template pose corrections and applies them from the next fixed-puzzle plan, while supporting clean Pi-side shutdown and `python3 main.py` startup.

**Architecture:** A new thread-safe `RuntimeTuningStore` owns the current immutable correction snapshot, atomic JSON persistence, backups, and audit log. `PlannerRouter` reads exactly one snapshot at the beginning of each fixed-puzzle plan; the dashboard reads and updates the same store through narrow GET/PUT endpoints. Existing `PuzzleSession` plans remain frozen, so a save never changes an executing task.

**Tech Stack:** Python 3.10, dataclasses, `threading.RLock`, atomic `os.replace`, Flask, pytest, existing OpenCV/UART runtime.

## Global Constraints

- Work only on the 2026 `26DianSai` V2 puzzle runtime.
- Expose only `fixed_puzzle.template_pose_corrections`; do not expose the global camera-to-magnet offset.
- Require exactly template IDs 1–4.
- Translation range is `[-20.0, 20.0] mm`; angle range is `[-15.0, 15.0]°`.
- A successful save affects the next `PlannerRouter.plan(PuzzleMode.FIXED_FOUR, frame)`, never the current frozen session.
- Do not change UART packets or send a shutdown command to STM32.
- `Ctrl+C` and `SIGTERM` release only Pi-side resources.
- Preserve explicit `--camera`, `--image`, and `--config` compatibility.
- Do not use `sudo`.
- Follow TDD: observe each focused test fail before production changes.

---

### Task 1: Thread-safe correction store and atomic persistence

**Files:**
- Create: `piece_vision/runtime/runtime_tuning.py`
- Create: `tests/test_runtime_tuning.py`

**Interfaces:**
- Consumes: `FixedTemplatePoseCorrection` from `piece_vision.metric_types`.
- Produces: `TemplateCorrectionSnapshot`, `RuntimeTuningStore.snapshot()`, and `RuntimeTuningStore.update_template_corrections()`.

- [ ] **Step 1: Write failing validation and snapshot tests**

```python
def test_store_normalizes_missing_templates_in_id_order(tmp_path):
    store = RuntimeTuningStore(
        config_path=write_config(tmp_path, corrections=[]),
        initial_corrections=(),
    )
    snapshot = store.snapshot()
    assert snapshot.revision == 0
    assert [item.template_id for item in snapshot.corrections] == [1, 2, 3, 4]
    assert all(item.translation_xy_mm == (0.0, 0.0) for item in snapshot.corrections)


@pytest.mark.parametrize(
    "correction",
    [
        FixedTemplatePoseCorrection(1, (20.1, 0.0), 0.0),
        FixedTemplatePoseCorrection(1, (0.0, -20.1), 0.0),
        FixedTemplatePoseCorrection(1, (0.0, 0.0), 15.1),
    ],
)
def test_store_rejects_out_of_range_values(tmp_path, correction):
    store = make_store(tmp_path)
    with pytest.raises(ValueError, match="template_correction_out_of_range"):
        store.update_template_corrections(
            replace_template_one(valid_corrections(), correction),
            expected_revision=0,
        )
```

- [ ] **Step 2: Run tests and verify the missing module failure**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_tuning.py
```

Expected: collection fails because `piece_vision.runtime.runtime_tuning` does not exist.

- [ ] **Step 3: Implement immutable snapshots and validation**

Create constants and public types:

```python
TEMPLATE_IDS = (1, 2, 3, 4)
TRANSLATION_LIMIT_MM = 20.0
THETA_LIMIT_DEG = 15.0

@dataclass(frozen=True)
class TemplateCorrectionSnapshot:
    revision: int
    corrections: tuple[FixedTemplatePoseCorrection, FixedTemplatePoseCorrection,
                       FixedTemplatePoseCorrection, FixedTemplatePoseCorrection]
    saved_at: str | None = None
    warning: str | None = None

class RevisionConflictError(ValueError):
    pass

class RuntimeTuningStore:
    def __init__(
        self,
        *,
        config_path: str | Path,
        initial_corrections: Sequence[FixedTemplatePoseCorrection],
    ) -> None:
        self._config_path = Path(config_path)
        self._lock = threading.RLock()
        self._snapshot = TemplateCorrectionSnapshot(
            revision=0,
            corrections=_normalize_initial(initial_corrections),
        )

    def snapshot(self) -> TemplateCorrectionSnapshot:
        with self._lock:
            return self._snapshot
```

Normalize missing initial templates to zero, reject duplicates/unknown IDs, sort by template ID, and return tuple snapshots under an `RLock`.

- [ ] **Step 4: Write failing persistence, revision, backup, and audit tests**

```python
def test_successful_update_changes_only_corrections_and_writes_audit(tmp_path):
    config_path = write_config(tmp_path, corrections=initial_payload())
    before = json.loads(config_path.read_text())
    store = RuntimeTuningStore(
        config_path=config_path,
        initial_corrections=valid_corrections(),
    )
    updated = corrections_with(template_id=2, xy=(-2.0, 1.0), theta=0.0)

    snapshot = store.update_template_corrections(updated, expected_revision=0)

    after = json.loads(config_path.read_text())
    assert snapshot.revision == 1
    assert after["fixed_puzzle"]["template_pose_corrections"][1] == {
        "template_id": 2,
        "translation_xy_mm": [-2.0, 1.0],
        "theta_deg": 0.0,
    }
    after["fixed_puzzle"]["template_pose_corrections"] = before["fixed_puzzle"]["template_pose_corrections"]
    assert after == before
    assert len(list((tmp_path / ".codex-backups/runtime-tuning").glob("*.json"))) == 1
    events = read_json_lines(tmp_path / "logs/runtime_config_changes.jsonl")
    assert events[0]["old_revision"] == 0
    assert events[0]["new_revision"] == 1


def test_revision_conflict_does_not_write_or_publish(tmp_path):
    store = make_store(tmp_path)
    store.update_template_corrections(valid_corrections(), expected_revision=0)
    before = store.snapshot()
    with pytest.raises(RevisionConflictError):
        store.update_template_corrections(valid_corrections(), expected_revision=0)
    assert store.snapshot() == before
```

- [ ] **Step 5: Implement atomic persistence**

Inside the store lock:

1. validate `expected_revision`;
2. validate and order four corrections;
3. parse the current JSON;
4. create `.codex-backups/runtime-tuning/` and `logs/`;
5. copy the original configuration to a microsecond timestamped backup;
6. replace only `fixed_puzzle.template_pose_corrections`;
7. write a same-directory temporary JSON with `json.dump(payload, stream, ensure_ascii=False, indent=2)`, flush and `os.fsync`;
8. call `os.replace`;
9. append the audit JSON line;
10. publish revision `N+1`.

Remove an uncommitted temporary file in `finally`. If audit append fails after replace, publish the new snapshot with `warning="audit_log_write_failed"`.

- [ ] **Step 6: Run focused tests**

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_tuning.py
```

Expected: all tests pass.

- [ ] **Step 7: Commit**

```bash
git add 26DianSai/piece_vision/runtime/runtime_tuning.py \
        26DianSai/tests/test_runtime_tuning.py
git commit -m "feat: add atomic runtime tuning store"
```

---

### Task 2: Read one correction snapshot per fixed plan

**Files:**
- Modify: `piece_vision/runtime/planner_router.py`
- Modify: `piece_vision/runtime/application.py`
- Modify: `tests/test_planner_router.py`
- Modify: `tests/test_live_runtime_application.py`

**Interfaces:**
- Consumes: a zero-argument callable returning a sequence of `FixedTemplatePoseCorrection`.
- Produces: the `fixed_template_pose_corrections_provider` constructor parameter on `PlannerRouter`.

- [ ] **Step 1: Update the fake solver to record pose corrections and write a failing provider test**

```python
class FakeSolver:
    def solve(
        self,
        observations,
        *,
        templates,
        target,
        params,
        placement_clearance_mm=0.0,
        pose_corrections=(),
    ):
        self.calls += 1
        self.pose_corrections = tuple(pose_corrections)
        return FixedPuzzleResult(
            success=True,
            plans=list(self.plans),
            failure_reason=None,
        )

def test_fixed_mode_reads_latest_pose_corrections_once_per_plan():
    versions = [corrections_with(template_id=2, xy=(-2.0, -2.0), theta=0.0)]
    calls = []
    def provider():
        calls.append(True)
        return versions[-1]
    router, solver = make_router_with_provider(provider)

    router.plan(PuzzleMode.FIXED_FOUR, valid_frame())
    versions.append(corrections_with(template_id=2, xy=(-2.0, 1.0), theta=0.0))
    router.plan(PuzzleMode.FIXED_FOUR, valid_frame())

    assert len(calls) == 2
    assert solver.pose_corrections[1].translation_xy_mm == (-2.0, 1.0)
```

- [ ] **Step 2: Run the focused test and verify it fails because the provider argument is unsupported**

```bash
/usr/bin/python3 -m pytest -q tests/test_planner_router.py -k latest_pose
```

- [ ] **Step 3: Implement provider injection**

Keep the existing tuple parameter for offline/backward compatibility. Add:

```python
fixed_template_pose_corrections_provider: (
    Callable[[], Sequence[FixedTemplatePoseCorrection]] | None
) = None
```

At the start of the fixed branch, call the provider once if present; otherwise use the existing tuple. Pass that local tuple to `FixedPuzzleSolver.solve()`.

- [ ] **Step 4: Write a failing live-builder wiring test**

Assert that the live application owns one `RuntimeTuningStore`, the dashboard receives that exact store, and the router provider returns its current corrections.

- [ ] **Step 5: Wire one store through `build_live_application()`**

Build the store from `config_path` and `settings.fixed_template_pose_corrections`. Pass `store.snapshot().corrections` through a zero-argument provider to `PlannerRouter`, and pass the store to `WebDashboard`.

- [ ] **Step 6: Run router and live-builder tests**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_planner_router.py \
  tests/test_live_runtime_application.py
```

- [ ] **Step 7: Commit**

```bash
git add 26DianSai/piece_vision/runtime/planner_router.py \
        26DianSai/piece_vision/runtime/application.py \
        26DianSai/tests/test_planner_router.py \
        26DianSai/tests/test_live_runtime_application.py
git commit -m "feat: apply template tuning on next fixed plan"
```

---

### Task 3: Add narrow tuning API and dashboard panel

**Files:**
- Modify: `piece_vision/runtime/web_dashboard.py`
- Modify: `tests/test_web_dashboard.py`

**Interfaces:**
- Consumes: optional `RuntimeTuningStore`.
- Produces: `GET/PUT /api/template-corrections` and the four-row tuning form.

- [ ] **Step 1: Add failing API tests**

```python
def test_template_correction_get_returns_ordered_snapshot(tmp_path):
    store = make_tuning_store(tmp_path)
    _, client = make_client(runtime_tuning_store=store)
    response = client.get("/api/template-corrections")
    assert response.status_code == 200
    assert response.get_json()["effective_policy"] == "next_fixed_plan"
    assert [x["template_id"] for x in response.get_json()["corrections"]] == [1, 2, 3, 4]

def test_template_correction_put_persists_and_returns_new_revision(tmp_path):
    store = make_tuning_store(tmp_path)
    _, client = make_client(runtime_tuning_store=store)
    payload = correction_payload(revision=0, template_two_y=1.0, template_four_x=-1.0)
    response = client.put("/api/template-corrections", json=payload)
    assert response.status_code == 200
    assert response.get_json()["revision"] == 1
    assert response.get_json()["message"] == "saved_for_next_fixed_plan"
```

Also cover malformed JSON/values as 400, stale revision as 409, and injected persistence failure as 500.

- [ ] **Step 2: Run API tests and verify 404 failures**

```bash
/usr/bin/python3 -m pytest -q tests/test_web_dashboard.py -k correction
```

- [ ] **Step 3: Implement API payload conversion**

Add helpers that serialize limits/snapshot and parse only:

```json
{
  "expected_revision": 0,
  "corrections": [
    {"template_id": 1, "translation_xy_mm": [0.0, 0.0], "theta_deg": 0.0}
  ]
}
```

Map `ValueError` to 400, `RevisionConflictError` to 409, and `OSError`/persistence errors to 500. Return 404 if the dashboard was built without a tuning store, preserving lightweight tests and offline compatibility.

- [ ] **Step 4: Add failing HTML/JavaScript assertions**

Assert the page contains four template input rows, `X 正=向右`, `Y 正=向下`,
`只影响 Place`, `下一次 0x01`, `/api/template-corrections`, and
`保存并应用到下一轮`.

- [ ] **Step 5: Implement the panel**

Add CSS for compact numeric inputs and status messages. On page load GET the snapshot. On save:

1. disable the button;
2. PUT current revision and all four rows;
3. render field/server errors in Chinese;
4. on 409 reload server values;
5. on 200 replace the local revision, show saved time, and state that the current frozen task is unchanged.

- [ ] **Step 6: Run dashboard tests**

```bash
/usr/bin/python3 -m pytest -q tests/test_web_dashboard.py
```

- [ ] **Step 7: Commit**

```bash
git add 26DianSai/piece_vision/runtime/web_dashboard.py \
        26DianSai/tests/test_web_dashboard.py
git commit -m "feat: add template correction tuning panel"
```

---

### Task 4: Default camera startup and SIGTERM-safe shutdown

**Files:**
- Modify: `piece_vision/runtime/application.py`
- Modify: `tests/test_live_runtime_application.py`

**Interfaces:**
- Produces: no-argument live startup and `LiveRuntimeApplication.request_stop()`.

- [ ] **Step 1: Write failing no-argument and stop-request tests**

```python
def test_no_argument_cli_runs_camera_with_default_config(monkeypatch):
    events = []
    built_paths = []
    class FakeLive:
        def start(self):
            events.append("start")
        def run_forever(self):
            events.append("run")
            raise KeyboardInterrupt
        def stop(self):
            events.append("stop")
    def fake_builder(config_path):
        built_paths.append(config_path)
        return FakeLive()
    monkeypatch.setattr(application_module, "build_live_application", fake_builder)
    assert main([]) == 0
    assert built_paths == [Path("config/runtime_v1.json")]
    assert events == ["start", "run", "stop"]

def test_request_stop_unblocks_run_forever():
    application, _, _ = make_live_application([])
    application.start()
    application.request_stop()
    application.run_forever()
    application.stop()
```

- [ ] **Step 2: Verify failures**

```bash
/usr/bin/python3 -m pytest -q tests/test_live_runtime_application.py \
  -k "no_argument or request_stop"
```

- [ ] **Step 3: Make source selection default to camera**

Change the mutually exclusive source group to `required=False`. In `main`, use live mode whenever `args.camera` is true or `args.image is None`. Keep the default config path unchanged.

- [ ] **Step 4: Add SIGTERM handler tests**

Extract a small helper that installs a SIGTERM handler calling `application.request_stop()` and restores the previous handler in `finally`. Mock `signal.signal` to assert registration/restoration without sending a real process signal.

- [ ] **Step 5: Implement request-stop and handler lifecycle**

`request_stop()` only sets `_stop_event`. `run_forever()` exits normally. The existing outer `finally` remains the sole owner of `application.stop()`, preserving the current idempotent resource order.

- [ ] **Step 6: Run lifecycle and CLI tests**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_live_runtime_application.py \
  tests/test_runtime_application.py
```

- [ ] **Step 7: Commit**

```bash
git add 26DianSai/piece_vision/runtime/application.py \
        26DianSai/tests/test_live_runtime_application.py
git commit -m "feat: simplify live startup and safe termination"
```

---

### Task 5: Full verification, deployment, and engineering summary

**Files:**
- Create: `docs/engineering-summaries/2026-07-31-runtime-template-hot-tuning.md`
- Modify: `docs/engineering-summaries/LATEST.md`
- Modify: `docs/engineering-summaries/README.md`

**Interfaces:**
- Produces: deployed B5 runtime and a complete change/overwrite record.

- [ ] **Step 1: Run full local verification**

```bash
/usr/bin/python3 -m pytest -q
/usr/bin/python3 -m compileall -q piece_vision main.py
git diff --check
```

Record the exact test count and exit statuses.

- [ ] **Step 2: Create a timestamped B5 backup**

Back up every file that deployment will overwrite under:

```text
.codex-backups/runtime-hot-tuning-YYYYMMDD-HHMMSS/
```

Write the exact before SHA-256 values into the engineering summary.

- [ ] **Step 3: Stop the current B5 process cleanly**

Send SIGINT to the exact `main.py` process, wait for exit, and verify PID 3438 or its successor no longer owns port 5000 or `/dev/ttyAMA10`.

- [ ] **Step 4: Deploy only the reviewed files**

Copy the new store, modified runtime/router/dashboard/application files, matching tests, spec, plan, and summary. Do not synchronize the entire repository and do not overwrite unrelated geometric solver files.

- [ ] **Step 5: Run B5 verification before restart**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_runtime_tuning.py \
  tests/test_planner_router.py \
  tests/test_web_dashboard.py \
  tests/test_live_runtime_application.py \
  tests/test_runtime_config.py \
  tests/test_fixed_puzzle_solver.py
/usr/bin/python3 -m compileall -q piece_vision main.py
```

- [ ] **Step 6: Start with the short command**

```bash
nohup /usr/bin/python3 main.py \
  > logs/runtime_YYYYMMDD_HHMMSS_hot_tuning.log 2>&1 </dev/null &
```

Verify the process, port 5000, `/api/status`, and `/api/template-corrections`.

- [ ] **Step 7: Exercise hot persistence without moving hardware**

GET revision N, PUT the same four corrections as revision N, verify revision N+1, backup creation, audit record, and unchanged current idle/frozen state. Restart once with `python3 main.py` and confirm the saved JSON is reloaded.

- [ ] **Step 8: Write and index the engineering summary**

Document:

- modification and deployment timestamps;
- every created/overwritten file;
- previous and final correction values;
- backup path and hashes;
- test/compile/API evidence;
- PID, log, and command;
- the fact that no STM32 task or mechanical movement was triggered;
- the operator procedure for moving template2 down and template4 left.

- [ ] **Step 9: Commit documentation and reviewed implementation**

Stage only files belonging to this feature. Do not stage unrelated pre-existing worktree changes.

```bash
git commit -m "feat: hot tune fixed template corrections"
```
