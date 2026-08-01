"""Small browser monitor for one-shot puzzle recognition and planning."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import threading
import time
from typing import Callable

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request
from werkzeug.serving import make_server

from piece_vision.metric_types import FixedTemplatePoseCorrection
from piece_vision.runtime.official_task_monitor import OfficialTaskMonitor
from piece_vision.runtime.planning_diagnostics import FixedPlanDiagnosticsStore
from piece_vision.runtime.preview_controller import PreviewController
from piece_vision.runtime.protocol import PuzzleMode
from piece_vision.runtime.puzzle_session import SessionPhase
from piece_vision.runtime.runtime_config import WebSettings
from piece_vision.runtime.runtime_tuning import (
    RevisionConflictError,
    RuntimeTuningStore,
    THETA_LIMIT_DEG,
    TRANSLATION_LIMIT_MM,
)


_MODE_VALUES = {
    "00": None,
    "01": PuzzleMode.FIXED_FOUR,
    "02": PuzzleMode.UNKNOWN_WHITE,
    "03": PuzzleMode.UNKNOWN_POKER,
}


_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>2026 E题视觉监视</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #071017;
      --panel: #101c25;
      --panel-2: #152631;
      --line: #29404d;
      --text: #eef6f7;
      --muted: #93aab5;
      --cyan: #3bd3d4;
      --yellow: #ffd166;
      --good: #65dc8a;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(circle at 20% 0%, #12303b 0, transparent 34rem),
        var(--bg);
      color: var(--text);
      font-family: Inter, "Noto Sans SC", "Microsoft YaHei", sans-serif;
    }
    main { width: min(1500px, 96vw); margin: 0 auto; padding: 24px 0 40px; }
    header {
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 18px;
    }
    h1 { margin: 0; font-size: clamp(24px, 3vw, 38px); letter-spacing: .04em; }
    .subtitle { color: var(--muted); margin-top: 7px; }
    #status {
      border: 1px solid var(--line);
      background: rgba(16, 28, 37, .9);
      border-radius: 999px;
      padding: 9px 15px;
      color: var(--cyan);
      white-space: nowrap;
    }
    .modes {
      display: grid;
      grid-template-columns: repeat(4, minmax(120px, 1fr));
      gap: 10px;
      margin-bottom: 18px;
    }
    .registration-controls {
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 18px;
      flex-wrap: wrap;
    }
    .registration-controls button { min-width: 120px; }
    #registration-lock-status {
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    button {
      appearance: none;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: var(--panel);
      color: var(--text);
      padding: 13px 10px;
      font: inherit;
      cursor: pointer;
      transition: .16s ease;
    }
    button:hover { transform: translateY(-1px); border-color: var(--cyan); }
    button.active {
      background: linear-gradient(135deg, #124957, #15646b);
      border-color: var(--cyan);
      box-shadow: 0 0 0 1px #3bd3d444 inset;
    }
    .visuals {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1.35fr);
      gap: 16px;
    }
    .live { margin-bottom: 18px; }
    .live .image-box {
      min-height: 0;
      aspect-ratio: 4 / 3;
      max-height: 70vh;
      background: #05090c;
    }
    .live .image-box img {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .card {
      background: linear-gradient(145deg, rgba(21,38,49,.97), rgba(11,22,29,.97));
      border: 1px solid var(--line);
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 18px 45px #0006;
    }
    .card h2 {
      margin: 0;
      padding: 15px 18px;
      border-bottom: 1px solid var(--line);
      font-size: 17px;
      font-weight: 650;
    }
    .image-box {
      min-height: 360px;
      display: grid;
      place-items: center;
      background:
        linear-gradient(45deg, #101a21 25%, transparent 25%),
        linear-gradient(-45deg, #101a21 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #101a21 75%),
        linear-gradient(-45deg, transparent 75%, #101a21 75%);
      background-size: 24px 24px;
      background-position: 0 0, 0 12px, 12px -12px, -12px 0;
    }
    .image-box img { display: none; width: 100%; height: auto; object-fit: contain; }
    .empty { color: var(--muted); text-align: center; padding: 30px; }
    .plans { margin-top: 16px; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
    th, td { padding: 13px 16px; text-align: right; border-bottom: 1px solid var(--line); }
    th { color: var(--muted); font-size: 13px; font-weight: 600; }
    th:first-child, td:first-child { text-align: left; }
    tbody tr:last-child td { border-bottom: 0; }
    tbody tr.active-plan {
      background: linear-gradient(90deg, #16545f99, #263d2b77);
      box-shadow: 4px 0 0 var(--cyan) inset;
    }
    .action {
      display: inline-block;
      margin-left: 8px;
      padding: 3px 7px;
      border-radius: 999px;
      background: #ffd16622;
      color: var(--yellow);
      font-size: 12px;
    }
    td.theta { color: var(--yellow); }
    td.vector { color: var(--good); }
    .tuning-copy { color: var(--muted); padding: 14px 16px 0; line-height: 1.7; }
    .tuning-actions {
      display: flex;
      align-items: center;
      gap: 14px;
      padding: 14px 16px 16px;
    }
    .tuning-actions button { min-width: 190px; }
    #tuning-status { color: var(--muted); }
    #tuning-status.good { color: var(--good); }
    #tuning-status.error { color: #ff7b7b; }
    .tuning-input {
      width: 100%;
      min-width: 90px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #071017;
      color: var(--text);
      padding: 9px 10px;
      font: inherit;
      font-variant-numeric: tabular-nums;
      text-align: right;
    }
    @media (max-width: 900px) {
      header { align-items: start; flex-direction: column; }
      .modes { grid-template-columns: repeat(2, 1fr); }
      .visuals { grid-template-columns: 1fr; }
      .image-box { min-height: 260px; }
    }
  </style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>2026 E题 · 视觉算法监视</h1>
      <div class="subtitle">正式任务结果冻结显示；实时画面仅用于观察运动，不会触发重新求解</div>
    </div>
    <div id="status">空闲</div>
    <div id="action-diagnostic"></div>
  </header>

  <section class="card live">
    <h2>实时相机 · 仅观察小车实际运动（不重新求解）</h2>
    <div class="image-box">
      <img id="live-camera" src="/stream/live.mjpg" alt="实时相机画面">
    </div>
  </section>

  <section class="modes" aria-label="本地预览模式">
    <button data-mode="00">0x00 空闲</button>
    <button data-mode="01">0x01 固定四片</button>
    <button data-mode="02">0x02 随机白片</button>
    <button data-mode="03">0x03 扑克牌</button>
  </section>

  <section class="registration-controls" aria-label="A4 registration controls">
    <button id="lock-registration">Lock H</button>
    <button id="pick-registration-corners">Pick corners</button>
    <button id="unlock-registration">Unlock H</button>
    <span id="registration-lock-status">H unlocked</span>
  </section>

  <section class="visuals">
    <article class="card">
      <h2>触发时刻的识别结果（冻结）</h2>
      <div class="image-box">
        <div class="empty" id="detection-empty">选择模式后显示轮廓、顶点、编号和抓取点</div>
        <img id="detection" alt="识别结果">
      </div>
    </article>
    <article class="card">
      <h2>触发时刻的拼图解析（冻结）</h2>
      <div class="image-box">
        <div class="empty" id="solution-empty">选择模式后显示 A4 毫米坐标拼合结果</div>
        <img id="solution" alt="拼图解析结果">
      </div>
    </article>
  </section>

  <section class="card plans">
    <h2>抓取矢量 / 放置矢量 / 旋转角</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>执行槽</th>
            <th>识别片 ID</th>
            <th>模板 ID</th>
            <th>Pick X / mm</th>
            <th>Pick Y / mm</th>
            <th>Place X / mm</th>
            <th>Place Y / mm</th>
            <th>Theta / °</th>
          </tr>
        </thead>
        <tbody id="plan-body">
          <tr><td colspan="8" class="empty">暂无运动计划</td></tr>
        </tbody>
      </table>
    </div>
  </section>
  <section class="card plans">
    <h2>固定四片模板补偿</h2>
    <div class="tuning-copy">
      X 正=向右，X 负=向左；Y 正=向下，Y 负=向上。<br>
      Pick X/Y 仅影响 0x11/21/31/41；Place X/Y 仅影响 0x12/22/32/42；θ 随 Pick 指令发送。<br>
      保存后从下一次 0x01 固定四片规划生效，当前已经冻结或正在执行的任务保持不变。
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th rowspan="2">模板</th><th colspan="2">抓取补偿 Pick</th><th colspan="2">放置补偿 Place</th><th rowspan="2">旋转 θ / °</th></tr>
          <tr><th>X / mm</th><th>Y / mm</th><th>X / mm</th><th>Y / mm</th></tr>
        </thead>
        <tbody id="tuning-body">
          <tr data-template-id="1"><td>template 1</td><td><input class="tuning-input tune-pick-x" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-pick-y" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-place-x" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-place-y" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-theta" type="number" min="-15" max="15" step="0.1"></td></tr>
          <tr data-template-id="2"><td>template 2</td><td><input class="tuning-input tune-pick-x" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-pick-y" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-place-x" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-place-y" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-theta" type="number" min="-15" max="15" step="0.1"></td></tr>
          <tr data-template-id="3"><td>template 3</td><td><input class="tuning-input tune-pick-x" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-pick-y" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-place-x" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-place-y" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-theta" type="number" min="-15" max="15" step="0.1"></td></tr>
          <tr data-template-id="4"><td>template 4</td><td><input class="tuning-input tune-pick-x" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-pick-y" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-place-x" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-place-y" type="number" min="-20" max="20" step="0.1"></td><td><input class="tuning-input tune-theta" type="number" min="-15" max="15" step="0.1"></td></tr>
        </tbody>
      </table>
    </div>
    <div class="tuning-actions">
      <button id="save-template-corrections" disabled>保存并应用到下一轮</button>
      <span id="tuning-status">正在读取当前配置…</span>
    </div>
  </section>
  <section class="card plans">
    <h2>动作实际发送记录</h2>
    <div class="table-wrap"><table><thead><tr><th>命令</th><th>绝对 A4 目标 X/Y / mm</th><th>动态 Pcamera X/Y / mm</th><th>实际发送 X/Y / mm</th><th>来源</th></tr></thead><tbody id="action-body"><tr><td colspan="5" class="empty">尚无动作</td></tr></tbody></table></div>
  </section>
  <section class="card plans">
    <h2>最近五次 0x01 规划诊断（仅数值，不存图片）</h2>
    <div class="tuning-copy" id="fixed-diagnostic-summary">尚无固定四片规划记录。</div>
    <div class="table-wrap"><table><thead><tr><th>时间 / 帧</th><th>A4 相机原点 X/Y / mm</th><th>template 1</th><th>template 2</th><th>template 3</th><th>template 4</th></tr></thead><tbody id="fixed-diagnostic-body"><tr><td colspan="6" class="empty">尚无固定四片规划记录。</td></tr></tbody></table></div>
  </section>
</main>
<script>
  const labels = {
    idle: "空闲",
    analyzing: "分析中…",
    success: "分析成功",
    unimplemented: "该模式暂未实现",
    not_ready: "未得到有效结果",
    planning: "正式任务求解中…",
    ready: "正式计划已冻结，等待执行",
    executing: "正式任务执行中",
    done: "正式任务执行完成",
    failed: "正式任务未得到有效结果"
  };
  let lastSignature = "";
  let tuningRevision = null;
  let pickingRegistrationCorners = false;
  let registrationCorners = [];
  let registrationYellowLine = [];

  function showImage(id, emptyId, available, generation, signature) {
    const image = document.getElementById(id);
    const empty = document.getElementById(emptyId);
    if (!available) {
      image.style.display = "none";
      image.removeAttribute("src");
      empty.style.display = "block";
      return;
    }
    image.src = `/image/${id}.jpg?v=${generation}-${encodeURIComponent(signature)}`;
    image.style.display = "block";
    empty.style.display = "none";
  }

  function renderPlans(plans, activeSlot, activeAction) {
    const body = document.getElementById("plan-body");
    if (!plans.length) {
      body.innerHTML = '<tr><td colspan="8" class="empty">暂无运动计划</td></tr>';
      return;
    }
    const n = value => Number(value).toFixed(1);
    const actionLabel = activeAction === "pick" ? "抓取" : "放置";
    body.innerHTML = plans.map(plan => `
      <tr class="${plan.slot === activeSlot ? "active-plan" : ""}">
        <td>槽 ${plan.slot}${plan.slot === activeSlot ? `<span class="action">当前${actionLabel}</span>` : ""}</td>
        <td>piece ${plan.instance_id}</td>
        <td>template ${plan.template_id}</td>
        <td class="vector">${n(plan.pick_dx_mm)}</td>
        <td class="vector">${n(plan.pick_dy_mm)}</td>
        <td class="vector">${n(plan.place_dx_mm)}</td>
        <td class="vector">${n(plan.place_dy_mm)}</td>
        <td class="theta">${n(plan.delta_theta_deg)}</td>
      </tr>`).join("");
  }

  function renderActions(actions) {
    const body = document.getElementById("action-body");
    if (!actions.length) { body.innerHTML = '<tr><td colspan="5" class="empty">尚无动作</td></tr>'; return; }
    const pair = value => value ? `${value[0].toFixed(1)}, ${value[1].toFixed(1)}` : "—";
    body.innerHTML = actions.map(item => `<tr><td>${item.command}</td><td>${pair(item.target_a4_mm)}</td><td>${pair(item.camera_origin_yellow_mm)}</td><td class="vector">${pair(item.sent_delta_mm)}</td><td>${item.method}</td></tr>`).join("");
  }

  function diagnosticSpan(values) {
    if (!values.length) return "-";
    return (Math.max(...values) - Math.min(...values)).toFixed(2);
  }

  function renderFixedDiagnostics(items) {
    const body = document.getElementById("fixed-diagnostic-body");
    const summary = document.getElementById("fixed-diagnostic-summary");
    if (!items.length) {
      body.innerHTML = '<tr><td colspan="6" class="empty">尚无固定四片规划记录。</td></tr>';
      summary.textContent = "尚无固定四片规划记录。";
      return;
    }
    const pair = value => value ? `${value[0].toFixed(1)}, ${value[1].toFixed(1)}` : "—";
    const text = plan => plan ? `Pick ${pair(plan.pick_delta_mm)}<br>Place ${pair(plan.place_delta_mm)}<br>θ ${plan.delta_theta_deg.toFixed(2)}° · RMS ${plan.fit_rms_mm.toFixed(2)}` : "-";
    body.innerHTML = items.slice().reverse().map(item => {
      const byTemplate = new Map(item.plans.map(plan => [plan.template_id, plan]));
      return `<tr><td>${item.captured_at}<br>frame ${item.frame_id}</td><td>${pair(item.camera_origin_yellow_mm)}</td>${[1,2,3,4].map(id => `<td>${text(byTemplate.get(id))}</td>`).join("")}</tr>`;
    }).join("");
    summary.textContent = [1,2,3,4].map(id => {
      const plans = items.map(item => item.plans.find(plan => plan.template_id === id)).filter(Boolean);
      const pickX = diagnosticSpan(plans.map(p => p.pick_delta_mm[0]));
      const pickY = diagnosticSpan(plans.map(p => p.pick_delta_mm[1]));
      const placeX = diagnosticSpan(plans.map(p => p.place_delta_mm[0]));
      const placeY = diagnosticSpan(plans.map(p => p.place_delta_mm[1]));
      const theta = diagnosticSpan(plans.map(p => p.delta_theta_deg));
      const rms = diagnosticSpan(plans.map(p => p.fit_rms_mm));
      return "T" + id + ": Pick Δ(" + pickX + ", " + pickY
        + ") mm；Place Δ(" + placeX + ", " + placeY
        + ") mm；θ Δ" + theta + "°；RMS Δ" + rms + " mm";
    }).join("　|　");
  }

  async function refresh() {
    try {
      const response = await fetch("/api/status", {cache: "no-store"});
      const state = await response.json();
      const source = state.source === "uart" ? "正式 UART" : "本地预览";
      const command = state.last_command ? ` · ${state.last_command}` : "";
      const failure = state.failure_reason ? ` · ${state.failure_reason}` : "";
      document.getElementById("status").textContent =
        `${source} · ${labels[state.phase] || "未就绪"}${command}${failure}`;
      const diagnostic = state.action_localization;
      const diagnosticText = !diagnostic ? "" :
        diagnostic.method === "dynamic"
          ? `动作定位：动态修正 · Δ图像(${diagnostic.translation_px[0].toFixed(1)}, ${diagnostic.translation_px[1].toFixed(1)}) px · 实发(${diagnostic.sent_delta_mm[0].toFixed(1)}, ${diagnostic.sent_delta_mm[1].toFixed(1)}) mm`
          : diagnostic.method === "initial"
            ? `动作定位：首帧基准 · 实发(${diagnostic.sent_delta_mm[0].toFixed(1)}, ${diagnostic.sent_delta_mm[1].toFixed(1)}) mm`
            : `动作定位：旧向量兜底 · ${diagnostic.reason || "定位不可用"} · 实发(${diagnostic.sent_delta_mm[0].toFixed(1)}, ${diagnostic.sent_delta_mm[1].toFixed(1)}) mm`;
      document.getElementById("action-diagnostic").textContent = diagnosticText;
      const lock = state.registration_lock || {};
      document.getElementById("registration-lock-status").textContent =
        lock.locked
          ? `H locked 路 confidence ${Number(lock.confidence || 0).toFixed(3)}`
          : "H unlocked";
      const mode = state.mode || "00";
      document.querySelectorAll("button[data-mode]").forEach(button => {
        button.classList.toggle(
          "active",
          state.source === "preview" && button.dataset.mode === mode
        );
      });
      const signature =
        `${state.source}-${state.generation}-${state.phase}-${state.last_command || ""}`;
      if (signature !== lastSignature) {
        showImage("detection", "detection-empty", state.has_detection, state.generation, signature);
        showImage("solution", "solution-empty", state.has_solution, state.generation, signature);
        renderPlans(state.plans, state.active_slot, state.active_action);
        renderActions(state.action_history || []);
        renderFixedDiagnostics(state.fixed_plan_diagnostics || []);
        lastSignature = signature;
      }
    } catch (_) {
      document.getElementById("status").textContent = "监视页未就绪";
    }
  }

  document.querySelectorAll("button[data-mode]").forEach(button => {
    button.addEventListener("click", async () => {
      await fetch("/api/mode", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({mode: button.dataset.mode})
      });
      await refresh();
    });
  });

  document.getElementById("lock-registration").addEventListener("click", async () => {
    const response = await fetch("/api/registration/lock", {method: "POST"});
    const payload = await response.json();
    document.getElementById("registration-lock-status").textContent =
      payload.success
        ? `H locked 路 confidence ${Number(payload.confidence || 0).toFixed(3)}`
        : `H lock failed 路 ${payload.failure_reason || "unknown"}`;
    await refresh();
  });

  document.getElementById("pick-registration-corners").addEventListener("click", () => {
    pickingRegistrationCorners = true;
    registrationCorners = [];
    registrationYellowLine = [];
    document.getElementById("registration-lock-status").textContent =
      "Pick TL, TR, BR, BL on live image";
  });

  async function submitManualRegistration() {
    pickingRegistrationCorners = false;
    const requestPayload = {corners_px: registrationCorners};
    if (registrationYellowLine.length === 2) {
      requestPayload.yellow_line_px = registrationYellowLine;
    }
    const response = await fetch("/api/registration/lock-corners", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(requestPayload)
    });
    const payload = await response.json();
    document.getElementById("registration-lock-status").textContent =
      payload.success
        ? (
            registrationYellowLine.length === 2
              ? "H locked - manual corners + yellow line"
              : "H locked - manual corners"
          )
        : `manual H failed - ${payload.failure_reason || "unknown"}`;
    registrationCorners = [];
    registrationYellowLine = [];
    await refresh();
  }

  document.getElementById("live-camera").addEventListener("click", async event => {
    if (!pickingRegistrationCorners) return;
    const image = event.currentTarget;
    const rect = image.getBoundingClientRect();
    const scaleX = 640 / Math.max(rect.width, 1);
    const scaleY = 480 / Math.max(rect.height, 1);
    registrationCorners.push([
      (event.clientX - rect.left) * scaleX,
      (event.clientY - rect.top) * scaleY
    ]);
    const labels = ["TL", "TR", "BR", "BL"];
    if (registrationCorners.length > 4) {
      registrationYellowLine.push(registrationCorners.pop());
      if (registrationYellowLine.length < 2) {
        document.getElementById("registration-lock-status").textContent =
          "Picked yellow top; pick yellow bottom, or press Enter to skip yellow";
        return;
      }
      await submitManualRegistration();
      return;
    }
    if (registrationCorners.length < 4) {
      document.getElementById("registration-lock-status").textContent =
        `Picked ${registrationCorners.length}/4 路 next ${labels[registrationCorners.length]}`;
      return;
    }
    document.getElementById("registration-lock-status").textContent =
      "Optional: pick yellow top/bottom, or press Enter to use board midline";
    return;
    pickingRegistrationCorners = false;
    const response = await fetch("/api/registration/lock-corners", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({corners_px: registrationCorners})
    });
    const payload = await response.json();
    document.getElementById("registration-lock-status").textContent =
      payload.success
        ? `H locked 路 manual corners`
        : `manual H failed 路 ${payload.failure_reason || "unknown"}`;
    registrationCorners = [];
    await refresh();
  });

  document.addEventListener("keydown", async event => {
    if (
      !pickingRegistrationCorners
      || event.key !== "Enter"
      || registrationCorners.length !== 4
    ) {
      return;
    }
    event.preventDefault();
    registrationYellowLine = [];
    await submitManualRegistration();
  });

  document.getElementById("unlock-registration").addEventListener("click", async () => {
    await fetch("/api/registration/unlock", {method: "POST"});
    document.getElementById("registration-lock-status").textContent = "H unlocked";
    await refresh();
  });

  function setTuningStatus(message, kind = "") {
    const status = document.getElementById("tuning-status");
    status.textContent = message;
    status.className = kind;
  }

  function renderTemplateCorrections(payload) {
    tuningRevision = payload.revision;
    payload.corrections.forEach(item => {
      const row = document.querySelector(
        `#tuning-body tr[data-template-id="${item.template_id}"]`
      );
      row.querySelector(".tune-pick-x").value = Number(item.pick_translation_xy_mm[0]).toFixed(1);
      row.querySelector(".tune-pick-y").value = Number(item.pick_translation_xy_mm[1]).toFixed(1);
      row.querySelector(".tune-place-x").value = Number(item.translation_xy_mm[0]).toFixed(1);
      row.querySelector(".tune-place-y").value = Number(item.translation_xy_mm[1]).toFixed(1);
      row.querySelector(".tune-theta").value = Number(item.theta_deg).toFixed(1);
    });
  }

  async function loadTemplateCorrections() {
    try {
      const response = await fetch("/api/template-corrections", {cache: "no-store"});
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "读取失败");
      renderTemplateCorrections(payload);
      document.getElementById("save-template-corrections").disabled = false;
      const saved = payload.saved_at ? ` · 最近保存 ${payload.saved_at}` : "";
      setTuningStatus(`revision ${payload.revision}${saved}`, "good");
    } catch (error) {
      setTuningStatus(`读取补偿失败：${error.message}`, "error");
    }
  }

  document.getElementById("save-template-corrections").addEventListener("click", async () => {
    const button = document.getElementById("save-template-corrections");
    button.disabled = true;
    setTuningStatus("正在保存…");
    const corrections = Array.from(
      document.querySelectorAll("#tuning-body tr[data-template-id]")
    ).map(row => ({
      template_id: Number(row.dataset.templateId),
      pick_translation_xy_mm: [
        Number.parseFloat(row.querySelector(".tune-pick-x").value),
        Number.parseFloat(row.querySelector(".tune-pick-y").value)
      ],
      translation_xy_mm: [
        Number.parseFloat(row.querySelector(".tune-place-x").value),
        Number.parseFloat(row.querySelector(".tune-place-y").value)
      ],
      theta_deg: Number.parseFloat(row.querySelector(".tune-theta").value)
    }));
    const values = corrections.flatMap(
      item => [
        ...item.pick_translation_xy_mm,
        ...item.translation_xy_mm,
        item.theta_deg
      ]
    );
    if (!values.every(Number.isFinite)) {
      setTuningStatus("保存失败：所有补偿输入都必须是数字", "error");
      button.disabled = false;
      return;
    }
    try {
      const response = await fetch("/api/template-corrections", {
        method: "PUT",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          expected_revision: tuningRevision,
          corrections
        })
      });
      const payload = await response.json();
      if (response.status === 409) {
        await loadTemplateCorrections();
        throw new Error("配置已被其他页面更新，已重新载入，请确认后再保存");
      }
      if (!response.ok) throw new Error(payload.error || "保存失败");
      renderTemplateCorrections(payload);
      const warning = payload.warning ? `；警告：${payload.warning}` : "";
      setTuningStatus(
        `已保存 revision ${payload.revision}，下一次 0x01 生效，当前冻结任务不变${warning}`,
        payload.warning ? "error" : "good"
      );
    } catch (error) {
      setTuningStatus(`保存失败：${error.message}`, "error");
    } finally {
      button.disabled = false;
    }
  });

  refresh();
  loadTemplateCorrections();
  setInterval(refresh, 400);
</script>
</body>
</html>
"""


def _plan_payload(snapshot) -> list[dict[str, float | int]]:
    return [
        {
            "slot": slot,
            "instance_id": plan.instance_id,
            "template_id": plan.template_id,
            "pick_dx_mm": plan.pick_delta_mm[0],
            "pick_dy_mm": plan.pick_delta_mm[1],
            "place_dx_mm": plan.place_delta_mm[0],
            "place_dy_mm": plan.place_delta_mm[1],
            "delta_theta_deg": plan.delta_theta_deg,
        }
        for slot, plan in enumerate(snapshot.control_plans, start=1)
    ]


def _action_payload(snapshot) -> list[dict[str, object]]:
    return [
        {
            "method": item.method,
            "command": f"0x{int(item.command):02X}",
            "target_a4_mm": list(item.target_a4_mm) if item.target_a4_mm else None,
            "camera_origin_yellow_mm": list(item.camera_origin_yellow_mm) if item.camera_origin_yellow_mm else None,
            "sent_delta_mm": list(item.sent_delta_mm),
        }
        for item in snapshot.action_history
    ]


def _template_correction_payload(snapshot) -> dict[str, object]:
    return {
        "revision": snapshot.revision,
        "saved_at": snapshot.saved_at,
        "warning": snapshot.warning,
        "effective_policy": "next_fixed_plan",
        "limits": {
            "translation_min_mm": -TRANSLATION_LIMIT_MM,
            "translation_max_mm": TRANSLATION_LIMIT_MM,
            "theta_min_deg": -THETA_LIMIT_DEG,
            "theta_max_deg": THETA_LIMIT_DEG,
        },
        "corrections": [
            {
                "template_id": item.template_id,
                "pick_translation_xy_mm": list(
                    item.pick_translation_xy_mm
                ),
                "translation_xy_mm": list(item.translation_xy_mm),
                "theta_deg": item.theta_deg,
            }
            for item in snapshot.corrections
        ],
    }


def _parse_template_corrections(
    value: object,
) -> tuple[FixedTemplatePoseCorrection, ...]:
    if not isinstance(value, list):
        raise ValueError("corrections_must_be_list")
    corrections = []
    for raw_item in value:
        if not isinstance(raw_item, dict):
            raise ValueError("correction_must_be_object")
        translation = raw_item.get("translation_xy_mm")
        if not isinstance(translation, list) or len(translation) != 2:
            raise ValueError("translation_xy_mm_must_have_two_values")
        pick_translation = raw_item.get("pick_translation_xy_mm")
        if (
            not isinstance(pick_translation, list)
            or len(pick_translation) != 2
        ):
            raise ValueError(
                "pick_translation_xy_mm_must_have_two_values"
            )
        try:
            corrections.append(
                FixedTemplatePoseCorrection(
                    template_id=raw_item["template_id"],
                    translation_xy_mm=translation,
                    theta_deg=raw_item["theta_deg"],
                    pick_translation_xy_mm=pick_translation,
                )
            )
        except KeyError as error:
            raise ValueError("correction_missing_field") from error
    return tuple(corrections)


def create_dashboard_app(
    preview: PreviewController,
    settings: WebSettings,
    *,
    official_monitor: OfficialTaskMonitor | None = None,
    live_frame_source=None,
    on_idle_requested: Callable[[], None] | None = None,
    runtime_tuning_store: RuntimeTuningStore | None = None,
    planning_diagnostics_store: FixedPlanDiagnosticsStore | None = None,
) -> Flask:
    if not isinstance(settings, WebSettings):
        raise ValueError("settings_must_be_WebSettings")
    app = Flask(__name__)

    def json_safe(value):
        if is_dataclass(value):
            return json_safe(asdict(value))
        if isinstance(value, dict):
            return {str(key): json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        if isinstance(value, np.ndarray):
            return json_safe(value.tolist())
        if isinstance(value, np.generic):
            return value.item()
        return value

    def displayed_snapshot():
        if official_monitor is not None:
            official = official_monitor.snapshot()
            if official.phase is not SessionPhase.IDLE:
                return "uart", official
        return "preview", preview.snapshot()

    @app.get("/")
    def index():
        return render_template_string(_PAGE), 200, {"Cache-Control": "no-store"}

    @app.get("/api/template-corrections")
    def template_corrections():
        if runtime_tuning_store is None:
            return jsonify({"error": "runtime_tuning_unavailable"}), 404
        return jsonify(
            _template_correction_payload(runtime_tuning_store.snapshot())
        )

    @app.put("/api/template-corrections")
    def update_template_corrections():
        if runtime_tuning_store is None:
            return jsonify({"error": "runtime_tuning_unavailable"}), 404
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "payload_must_be_object"}), 400
        try:
            corrections = _parse_template_corrections(
                payload.get("corrections")
            )
            snapshot = runtime_tuning_store.update_template_corrections(
                corrections,
                expected_revision=payload.get("expected_revision"),
            )
        except RevisionConflictError:
            return jsonify({"error": "revision_conflict"}), 409
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except OSError:
            return jsonify({"error": "runtime_config_write_failed"}), 500
        result = _template_correction_payload(snapshot)
        result["message"] = "saved_for_next_fixed_plan"
        return jsonify(result)

    @app.post("/api/mode")
    def select_mode():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"accepted": False}), 400
        raw_mode = payload.get("mode")
        if raw_mode not in _MODE_VALUES:
            return jsonify({"accepted": False}), 400
        preview.request_mode(_MODE_VALUES[raw_mode])
        if raw_mode == "00" and on_idle_requested is not None:
            on_idle_requested()
        return jsonify({"accepted": True}), 202

    @app.post("/api/registration/lock")
    def lock_registration():
        lock_current = getattr(preview, "lock_current_registration", None)
        if not callable(lock_current):
            return jsonify(
                {
                    "success": False,
                    "failure_reason": "registration_lock_unavailable",
                }
            ), 503
        payload = lock_current()
        status_code = 200 if payload.get("success") else 409
        return jsonify(json_safe(payload)), status_code

    @app.post("/api/registration/lock-corners")
    def lock_registration_corners():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(
                {
                    "success": False,
                    "failure_reason": "invalid_payload",
                }
            ), 400
        lock_manual = getattr(preview, "lock_manual_registration", None)
        if not callable(lock_manual):
            return jsonify(
                {
                    "success": False,
                    "failure_reason": "manual_registration_unavailable",
                }
            ), 503
        result = lock_manual(
            payload.get("corners_px"),
            yellow_line_px=payload.get("yellow_line_px"),
        )
        status_code = 200 if result.get("success") else 409
        return jsonify(json_safe(result)), status_code

    @app.post("/api/registration/unlock")
    def unlock_registration():
        unlock = getattr(preview, "unlock_registration", None)
        if not callable(unlock):
            return jsonify(
                {
                    "success": False,
                    "failure_reason": "registration_lock_unavailable",
                }
            ), 503
        return jsonify(json_safe(unlock()))

    @app.get("/api/status")
    def status():
        source, snapshot = displayed_snapshot()
        mode = (
            snapshot.requested_mode
            if source == "uart"
            else snapshot.mode
        )
        last_command = (
            snapshot.last_command
            if source == "uart"
            else None
        )
        action_localization = (
            snapshot.action_localization
            if source == "uart"
            else None
        )
        return jsonify(
            {
                "generation": snapshot.generation,
                "phase": snapshot.phase.value,
                "mode": (
                    f"{int(mode):02X}"
                    if mode is not None
                    else None
                ),
                "plans": _plan_payload(snapshot),
                "has_detection": snapshot.detection_frame is not None,
                "has_solution": snapshot.solution_frame is not None,
                "failure_reason": snapshot.failure_reason,
                "registration_diagnostics": json_safe(
                    snapshot.registration_diagnostics
                ),
                "registration_lock": json_safe(
                    preview.registration_lock_status()
                    if hasattr(preview, "registration_lock_status")
                    else {"locked": False, "available": False}
                ),
                "solver_diagnostics": json_safe(snapshot.solver_diagnostics),
                "source": source,
                "active_slot": (
                    snapshot.active_slot if source == "uart" else None
                ),
                "active_action": (
                    snapshot.active_action if source == "uart" else None
                ),
                "last_command": (
                    f"0x{int(last_command):02X}"
                    if last_command is not None
                    else None
                ),
                "action_localization": (
                    {
                        "method": action_localization.method,
                        "command": (
                            f"0x{int(action_localization.command):02X}"
                        ),
                        "frame_id": action_localization.frame_id,
                        "translation_px": (
                            list(action_localization.translation_px)
                            if action_localization.translation_px is not None
                            else None
                        ),
                        "camera_origin_yellow_mm": (
                            list(
                                action_localization.camera_origin_yellow_mm
                            )
                            if action_localization.camera_origin_yellow_mm
                            is not None
                            else None
                        ),
                        "sent_delta_mm": list(
                            action_localization.sent_delta_mm
                        ),
                        "elapsed_ms": action_localization.elapsed_ms,
                        "reason": (
                            action_localization.failure_reason
                        ),
                    }
                    if action_localization is not None
                    else None
                ),
                "action_history": (
                    _action_payload(snapshot) if source == "uart" else []
                ),
                "fixed_plan_diagnostics": (
                    planning_diagnostics_store.recent()
                    if planning_diagnostics_store is not None
                    else []
                ),
            }
        )

    def encoded_image(field: str):
        _, snapshot = displayed_snapshot()
        image = getattr(snapshot, field)
        if image is None:
            return Response(status=404)
        success, encoded = cv2.imencode(
            ".jpg",
            image,
            (cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality),
        )
        if not success:
            return Response(status=404)
        return Response(encoded.tobytes(), mimetype="image/jpeg")

    @app.get("/image/detection.jpg")
    def detection_image():
        return encoded_image("detection_frame")

    @app.get("/image/solution.jpg")
    def solution_image():
        return encoded_image("solution_frame")

    @app.get("/stream/live.mjpg")
    def live_stream():
        if live_frame_source is None:
            return Response(status=404)

        def frames():
            last_frame_id = -1
            while True:
                snapshot = live_frame_source.latest(copy_frame=True)
                if (
                    snapshot is None
                    or snapshot.frame_id == last_frame_id
                ):
                    time.sleep(settings.publish_interval_s)
                    continue
                success, encoded = cv2.imencode(
                    ".jpg",
                    snapshot.frame,
                    (
                        cv2.IMWRITE_JPEG_QUALITY,
                        settings.jpeg_quality,
                    ),
                )
                if not success:
                    time.sleep(settings.publish_interval_s)
                    continue
                last_frame_id = snapshot.frame_id
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Cache-Control: no-store\r\n\r\n"
                    + encoded.tobytes()
                    + b"\r\n"
                )
                time.sleep(settings.publish_interval_s)

        return Response(
            frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    return app


class WebDashboard:
    def __init__(
        self,
        *,
        preview: PreviewController,
        settings: WebSettings,
        official_monitor: OfficialTaskMonitor | None = None,
        live_frame_source=None,
        on_idle_requested: Callable[[], None] | None = None,
        runtime_tuning_store: RuntimeTuningStore | None = None,
        planning_diagnostics_store: FixedPlanDiagnosticsStore | None = None,
    ) -> None:
        if not isinstance(settings, WebSettings):
            raise ValueError("settings_must_be_WebSettings")
        self._settings = settings
        self._app = create_dashboard_app(
            preview,
            settings,
            official_monitor=official_monitor,
            live_frame_source=live_frame_source,
            on_idle_requested=on_idle_requested,
            runtime_tuning_store=runtime_tuning_store,
            planning_diagnostics_store=planning_diagnostics_store,
        )
        self._server = None
        self._thread: threading.Thread | None = None

    @property
    def app(self) -> Flask:
        return self._app

    def start(self) -> None:
        if self._thread is not None:
            return
        self._server = make_server(
            self._settings.host,
            self._settings.port,
            self._app,
            threaded=True,
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="puzzle-web-dashboard",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
