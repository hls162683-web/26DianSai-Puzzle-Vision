# Template Pick Compensation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add independent per-template Pick X/Y hot tuning while retaining every existing Place X/Y/θ setting and UART packet format.

**Architecture:** Extend `FixedTemplatePoseCorrection` with a backwards-compatible `pick_translation_xy_mm` default. The fixed solver alone applies it to `PiecePlacementPlan.pick_grip_mm`; existing motion transformation then sends it for Pick commands. The tuning store and dashboard persist the extra field atomically in the existing card.

**Tech Stack:** Python 3.10, dataclasses, pytest, Flask embedded HTML/JavaScript, JSON runtime configuration.

## Global Constraints

- `pick_translation_xy_mm` is per-template, defaults to `[0.0, 0.0]`, and each component is in `[-20.0, 20.0] mm`.
- Existing `translation_xy_mm` remains Place X/Y and `theta_deg` remains rotation; do not rename or reset them.
- Pick tuning only changes `pick_grip_mm`; it must not alter target centroid, `place_grip_mm`, or `delta_theta_deg`.
- Do not modify UART frames, STM32, camera/calibration, or `magnet_home_yellow_mm`.
- Save affects the next `0x01`, never a frozen task; deployment must not upload `config/runtime_v1.json`.

---

### Task 1: Add a backwards-compatible Pick field

**Files:**
- Modify: `piece_vision/metric_types.py:157-190`
- Modify: `piece_vision/runtime/runtime_config.py:100-140`
- Modify: `tests/test_metric_types.py`
- Modify: `tests/test_runtime_config.py`

**Interfaces:**
- Produces `FixedTemplatePoseCorrection.pick_translation_xy_mm: XY = (0.0, 0.0)`.
- `load_runtime_settings()` accepts omitted `pick_translation_xy_mm` as zero.

- [ ] **Step 1: Write failing tests**

```python
def test_fixed_template_correction_defaults_pick_translation_to_zero():
    assert FixedTemplatePoseCorrection(2).pick_translation_xy_mm == (0.0, 0.0)

def test_runtime_config_loads_template_pick_translation_when_present(tmp_path):
    payload = runtime_payload()
    payload["fixed_puzzle"]["template_pose_corrections"] = [{
        "template_id": 2, "translation_xy_mm": [-1.0, 2.5],
        "pick_translation_xy_mm": [1.0, -0.5], "theta_deg": -0.5,
    }]
    settings = load_runtime_settings(write_runtime_json(tmp_path, payload))
    assert settings.fixed_template_pose_corrections[0].pick_translation_xy_mm == (1.0, -0.5)
```

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_metric_types.py -k pick_translation
/usr/bin/python3 -m pytest -q tests/test_runtime_config.py -k pick_translation
```

Expected: FAIL because the field and loader support do not yet exist.

- [ ] **Step 3: Implement the minimal field and loader default**

```python
pick_translation_xy_mm: XY = (0.0, 0.0)
```

Append the field after `theta_deg`, validate it with `_xy`, and pass
`correction_data.get("pick_translation_xy_mm", (0.0, 0.0))` from the loader.

- [ ] **Step 4: Verify GREEN**

Run the Step 2 commands. Expected: all selected tests pass.

- [ ] **Step 5: Commit**

```bash
git add piece_vision/metric_types.py piece_vision/runtime/runtime_config.py tests/test_metric_types.py tests/test_runtime_config.py
git commit -m "feat: load template pick translations"
```

### Task 2: Apply Pick tuning only to fixed-plan Pick targets

**Files:**
- Modify: `piece_vision/fixed_puzzle_solver.py:60-135`
- Modify: `tests/test_fixed_puzzle_solver.py`
- Modify: `tests/test_board_frame.py`

**Interfaces:**
- Consumes `FixedTemplatePoseCorrection.pick_translation_xy_mm`.
- Produces a shifted `PiecePlacementPlan.pick_grip_mm` only for the matched template.

- [ ] **Step 1: Write failing solver and transform tests**

```python
def test_solver_applies_pick_translation_without_changing_place_or_theta():
    observations = make_observations()
    kwargs = {"templates": fixed_e_problem_templates(),
              "target": TargetPlacement(origin_xy_mm=(175.0, 75.0))}
    baseline = FixedPuzzleSolver().solve(observations, **kwargs)
    tuned = FixedPuzzleSolver().solve(
        observations,
        **kwargs,
        pose_corrections=[
            FixedTemplatePoseCorrection(
                2, pick_translation_xy_mm=(1.5, -2.0)
            )
        ],
    )
    assert tuned.plans[1].pick_grip_mm == pytest.approx(
        np.asarray(baseline.plans[1].pick_grip_mm) + (1.5, -2.0)
    )
    assert tuned.plans[1].place_grip_mm == pytest.approx(
        baseline.plans[1].place_grip_mm
    )
    assert tuned.plans[1].delta_theta_deg == baseline.plans[1].delta_theta_deg

def test_motion_transform_sends_shifted_pick_and_unchanged_place():
    plan = make_piece_plan(pick_grip_mm=(61.5, 78.0))
    transformed = make_transform().transform_plan(plan)
    assert transformed.pick_delta_mm == (-87.0, -72.0)
    assert transformed.place_delta_mm == (71.5, -40.0)
```

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_fixed_puzzle_solver.py -k pick_translation
/usr/bin/python3 -m pytest -q tests/test_board_frame.py -k pick_translation
```

Expected: FAIL because Pick currently equals the observed grip point.

- [ ] **Step 3: Implement the isolated Pick target calculation**

```python
pick_translation = np.zeros(2) if correction is None else np.asarray(
    correction.pick_translation_xy_mm, dtype=np.float64
)
pick_grip = np.asarray(observation.grip_point_mm, dtype=np.float64) + pick_translation
```

Pass `tuple(pick_grip)` to the plan. Keep the existing `current_grip_offset` and
`place_grip` calculation based on `observation.grip_point_mm`.

- [ ] **Step 4: Verify GREEN**

Run the Step 2 commands. Expected: all selected tests pass.

- [ ] **Step 5: Commit**

```bash
git add piece_vision/fixed_puzzle_solver.py tests/test_fixed_puzzle_solver.py tests/test_board_frame.py
git commit -m "feat: apply independent template pick tuning"
```

### Task 3: Persist both correction groups and rewrite the card

**Files:**
- Modify: `piece_vision/runtime/runtime_tuning.py:20-175`
- Modify: `piece_vision/runtime/web_dashboard.py:260-610`
- Modify: `tests/test_runtime_tuning.py`
- Modify: `tests/test_web_dashboard.py`

**Interfaces:**
- GET/PUT correction rows contain `template_id`, `pick_translation_xy_mm`, `translation_xy_mm`, and `theta_deg`.
- The store rejects any Pick component outside `[-20.0, 20.0]`.

- [ ] **Step 1: Write failing store, API, and page tests**

First extend the existing runtime-tuning test helper to
`correction(template_id, xy=(0.0, 0.0), theta=0.0, pick_xy=(0.0, 0.0))` and
the existing dashboard helper to `tuning_payload(expected_revision=0,
pick_xy=(0.0, 0.0))`; both helpers must emit `pick_translation_xy_mm`.

```python
def test_store_persists_pick_translation_and_keeps_unrelated_config(tmp_path):
    config_path = write_config(tmp_path, payload(valid_corrections()))
    store = RuntimeTuningStore(
        config_path=config_path, initial_corrections=valid_corrections()
    )
    snapshot = store.update_template_corrections(
        (
            correction(1, pick_xy=(1.0, 0.0)),
            correction(2), correction(3), correction(4),
        ),
        expected_revision=0,
    )
    assert snapshot.corrections[0].pick_translation_xy_mm == (1.0, 0.0)
    persisted = json.loads(config_path.read_text(encoding="utf-8"))
    assert persisted["fixed_puzzle"]["template_pose_corrections"][0][
        "pick_translation_xy_mm"
    ] == [1.0, 0.0]

def test_template_correction_put_round_trips_pick_translation(tmp_path):
    result = client.put(
        "/api/template-corrections", json=tuning_payload(pick_xy=(1.0, -0.5))
    ).get_json()
    assert result["corrections"][0]["pick_translation_xy_mm"] == [1.0, -0.5]

def test_index_explains_pick_place_command_mapping():
    page = client.get("/").get_data(as_text=True)
    assert "Pick X/Y 仅影响 0x11/21/31/41" in page
    assert "Place X/Y 仅影响 0x12/22/32/42" in page
```

- [ ] **Step 2: Verify RED**

Run:

```bash
/usr/bin/python3 -m pytest -q tests/test_runtime_tuning.py tests/test_web_dashboard.py
```

Expected: new tests fail because the field, API, and DOM inputs do not exist.

- [ ] **Step 3: Implement storage/API and the compact dual-group UI**

Extend runtime-store validation, persistence, audit old/new values, API serialization and parsing with `pick_translation_xy_mm`. Preserve `translation_xy_mm` as Place. Use the following table header and five input classes: `tune-pick-x`, `tune-pick-y`, `tune-place-x`, `tune-place-y`, `tune-theta`.

```html
<tr><th rowspan="2">模板</th><th colspan="2">抓取补偿 Pick</th><th colspan="2">放置补偿 Place</th><th rowspan="2">旋转 θ / °</th></tr>
<tr><th>X / mm</th><th>Y / mm</th><th>X / mm</th><th>Y / mm</th></tr>
```

Keep one save button and explicitly render all three command mappings in the card copy.

- [ ] **Step 4: Verify GREEN**

Run the Step 2 command. Expected: all focused tests pass.

- [ ] **Step 5: Commit**

```bash
git add piece_vision/runtime/runtime_tuning.py piece_vision/runtime/web_dashboard.py tests/test_runtime_tuning.py tests/test_web_dashboard.py
git commit -m "feat: expose pick and place template tuning"
```

### Task 4: Verify, deploy safely, and document

**Files:**
- Create: `docs/engineering-summaries/2026-07-31-template-pick-compensation.md`
- Modify: `docs/engineering-summaries/LATEST.md`
- Modify: `docs/engineering-summaries/README.md`

**Interfaces:**
- Consumes feature commits from Tasks 1–3.
- Produces a B5 deployment that preserves the current runtime config values.

- [ ] **Step 1: Run complete local verification**

```bash
/usr/bin/python3 -m pytest -q
/usr/bin/python3 -m compileall -q piece_vision main.py
git diff --check
```

Expected: all tests pass, compilation exits zero, and no whitespace errors.

- [ ] **Step 2: Back up exact B5 targets before stopping the verified Pi PID**

Create `.codex-backups/template-pick-compensation-<timestamp>/` containing every source/test/doc file to be overwritten and `config/runtime_v1.json`. Record config SHA-256, mtime, and all four current values. Resolve the exact `/usr/bin/python3 main.py` PID, send only SIGINT, and verify port 5000 releases. Do not call PUT or send an STM32 command.

- [ ] **Step 3: Deploy only reviewed files and verify on B5**

Use an explicit `rsync -aR` list that excludes `config/runtime_v1.json`. Then run:

```bash
/usr/bin/python3 -m pytest -q tests/test_metric_types.py tests/test_runtime_config.py tests/test_fixed_puzzle_solver.py tests/test_board_frame.py tests/test_runtime_tuning.py tests/test_web_dashboard.py
/usr/bin/python3 -m compileall -q piece_vision main.py
```

- [ ] **Step 4: Restart and perform read-only checks**

Launch `/usr/bin/python3 main.py`. Verify one process owns port 5000 and `/dev/video0`, GET `/api/status`, `/api/template-corrections`, and `/`; confirm Pick is zero, current Place/θ values and config SHA are unchanged, and the new command mapping text is present. Do not initiate `0x01` or save from UI.

- [ ] **Step 5: Commit deployment handoff**

Record timestamp, backup directory, overwritten/new files, configuration hash and values, tests, process/API checks, hardware state, and startup command. Then run:

```bash
git add docs/engineering-summaries
git commit -m "docs: record template pick tuning deployment"
```
