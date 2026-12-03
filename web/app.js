/* OmniBot-MCT · 衡准智测 工作台前端 */
(() => {
  "use strict";

  const TITLES = {
    overview: "总览",
    modeling: "平台建模",
    calibration: "传感器标定",
    testing: "运动测试",
    diagnosis: "诊断",
    report: "报告",
  };

  const SPEC_FIELDS = [
    ["name", "平台名称", "text"],
    ["chassis_type", "底盘类型", "select", [
      ["diff", "差速"], ["ackermann", "阿克曼"], ["omni", "麦克纳姆全向"],
    ]],
    ["wheel_radius_m", "轮半径 (m)", "number"],
    ["track_width_m", "轮距 (m)", "number"],
    ["wheelbase_m", "轴距 (m)", "number"],
    ["gear_ratio", "减速比", "number"],
    ["encoder_cpr", "编码器线数", "number"],
    ["mass_kg", "质量 (kg)", "number"],
    ["length_m", "车长 (m)", "number"],
    ["width_m", "车宽 (m)", "number"],
    ["max_speed_mps", "最大线速度 (m/s)", "number"],
    ["max_yaw_rate_rps", "最大角速度 (rad/s)", "number"],
    ["max_steer_deg", "最大转角 (°)", "number"],
  ];

  const state = {
    pid: "MCT-D1",
    view: "overview",
    meta: null,
    platforms: [],
    platform: null,
    status: null,
    calibrations: {},
    tests: {},
    selectedKind: "odometry",
    lastCompare: null,
    live: { ideal: [], gt: [], odo: [], running: false },
    liveWaiter: null,
    liveTarget: "test", // "test" | "demo"
    demoRunning: false,
    selectedScenario: "baseline",
    ws: null,
  };

  const CASE_LABEL = {
    straight: "直线 5m",
    spin: "原地旋转",
    square: "方形轨迹",
    figure8: "8字轨迹",
  };

  const SCENARIOS = [
    { id: "baseline", title: "基线漂移", desc: "名义参数下的直线与方形轨迹误差", needDiff: true },
    { id: "odometry", title: "里程计闭环", desc: "轮径 / 轮距标定与直行误差对比", needDiff: true },
    { id: "imu", title: "IMU 标定", desc: "陀螺零偏、Allan 方差与加计六位置", needDiff: false },
    { id: "camera", title: "相机内参", desc: "焦距、主点与径向畸变估计", needDiff: false },
    { id: "extrinsic", title: "外参标定", desc: "激光与相机相对底盘安装位姿", needDiff: true },
    { id: "timesync", title: "时间同步", desc: "IMU 与里程计时间偏移估计", needDiff: false },
    { id: "acceptance", title: "验收对比", desc: "方形与 8 字轨迹标定前后对比", needDiff: true },
    { id: "report", title: "验收报告", desc: "报告预览与参数导出", needDiff: false },
  ];

  const $ = (id) => document.getElementById(id);
  const toastEl = $("toast");

  function toast(msg, isError) {
    toastEl.textContent = msg;
    toastEl.className = "toast show" + (isError ? " error" : "");
    clearTimeout(toastEl._t);
    toastEl._t = setTimeout(() => toastEl.classList.remove("show"), 2800);
  }

  function settings() {
    return {
      noise_scale: Number($("noise-slider").value),
      slip_pct: Number($("slip-slider").value),
      seed: Number($("seed-input").value) || 0,
    };
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = text; }
    if (!res.ok) {
      const detail = (data && data.detail) || text || res.statusText;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  function badge(verdict) {
    if (!verdict) return '<span class="badge na">未执行</span>';
    const map = { pass: "合格", warn: "风险", fail: "不合格" };
    return `<span class="badge ${verdict}">${map[verdict] || verdict}</span>`;
  }

  function clearCanvas(canvas) {
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return ctx;
  }

  function drawPaths(canvas, series, opts = {}) {
    const ctx = clearCanvas(canvas);
    const pts = series.flatMap((s) => s.path || []);
    if (!pts.length) {
      ctx.fillStyle = "#8b98a8";
      ctx.font = "13px system-ui";
      ctx.fillText(opts.empty || "暂无轨迹数据", 20, 30);
      return;
    }
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    const x0 = Math.min(...xs);
    const x1 = Math.max(...xs);
    const y0 = Math.min(...ys);
    const y1 = Math.max(...ys);
    const span = Math.max(x1 - x0, y1 - y0, 1e-6);
    const pad = 28;
    const scale = Math.min((canvas.width - 2 * pad) / span, (canvas.height - 2 * pad) / span);
    const ox = (canvas.width - (x1 - x0) * scale) / 2 - x0 * scale;
    const oy = (canvas.height + (y1 - y0) * scale) / 2 + y0 * scale;
    const tr = (p) => [ox + p[0] * scale, oy - p[1] * scale];

    // grid
    ctx.strokeStyle = "rgba(255,255,255,0.05)";
    ctx.lineWidth = 1;
    for (let g = Math.floor(x0); g <= Math.ceil(x1); g++) {
      const a = tr([g, y0]);
      const b = tr([g, y1]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    for (let g = Math.floor(y0); g <= Math.ceil(y1); g++) {
      const a = tr([x0, g]);
      const b = tr([x1, g]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }

    series.forEach((s) => {
      if (!s.path || s.path.length < 2) return;
      ctx.beginPath();
      s.path.forEach((p, i) => {
        const [x, y] = tr(p);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      if (s.dash) ctx.setLineDash(s.dash); else ctx.setLineDash([]);
      ctx.stroke();
      ctx.setLineDash([]);
      const end = tr(s.path[s.path.length - 1]);
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(end[0], end[1], 3.5, 0, Math.PI * 2);
      ctx.fill();
    });

    // legend
    let lx = 14;
    series.forEach((s) => {
      if (!s.label) return;
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, canvas.height - 18, 12, 3);
      ctx.fillStyle = "#9aa8b5";
      ctx.font = "11px system-ui";
      ctx.fillText(s.label, lx + 16, canvas.height - 12);
      lx += 16 + ctx.measureText(s.label).width + 14;
    });
  }

  function drawSeriesXY(canvas, xs, ysList, colors, labels) {
    const ctx = clearCanvas(canvas);
    const allY = ysList.flat();
    if (!xs.length || !allY.length) return;
    const pad = { l: 42, r: 16, t: 16, b: 28 };
    const x0 = Math.min(...xs);
    const x1 = Math.max(...xs);
    const y0 = Math.min(...allY);
    const y1 = Math.max(...allY);
    const sx = (canvas.width - pad.l - pad.r) / Math.max(x1 - x0, 1e-9);
    const sy = (canvas.height - pad.t - pad.b) / Math.max(y1 - y0, 1e-9);
    const tx = (x) => pad.l + (x - x0) * sx;
    const ty = (y) => canvas.height - pad.b - (y - y0) * sy;
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, canvas.height - pad.b);
    ctx.lineTo(canvas.width - pad.r, canvas.height - pad.b);
    ctx.stroke();
    ysList.forEach((ys, i) => {
      ctx.beginPath();
      ys.forEach((y, j) => {
        const X = tx(xs[j]);
        const Y = ty(y);
        if (j === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
      });
      ctx.strokeStyle = colors[i];
      ctx.lineWidth = 1.6;
      ctx.stroke();
    });
    ctx.fillStyle = "#9aa8b5";
    ctx.font = "11px system-ui";
    labels.forEach((lb, i) => ctx.fillText(lb, pad.l + i * 90, 14));
  }

  function drawCalibrationCharts(result, canvasEl) {
    const canvas = canvasEl || $("cal-canvas");
    if (!result || !result.charts) {
      clearCanvas(canvas);
      return;
    }
    const c = result.charts;
    const kind = result.kind;
    if (c.paths) {
      drawPaths(canvas, [
        { path: c.paths.gt, color: "#e8edf3", dash: [5, 4], label: "真值轨迹", width: 1.5 },
        { path: c.paths.odo_nominal, color: "#fbbf24", label: "名义里程计" },
        { path: c.paths.odo_calibrated, color: "#2dd4bf", label: "标定后里程计" },
      ]);
      return;
    }
    if (c.allan) {
      const ctx = clearCanvas(canvas);
      const tau = c.allan.tau;
      const logT = tau.map(Math.log10);
      const series = ["x", "y", "z"].map((a) => c.allan[a].map(Math.log10));
      const colors = ["#2dd4bf", "#38bdf8", "#fbbf24"];
      const pad = { l: 48, r: 16, t: 20, b: 36 };
      const all = series.flat();
      const x0 = Math.min(...logT);
      const x1 = Math.max(...logT);
      const y0 = Math.min(...all);
      const y1 = Math.max(...all);
      const sx = (canvas.width - pad.l - pad.r) / (x1 - x0 || 1);
      const sy = (canvas.height - pad.t - pad.b) / (y1 - y0 || 1);
      const tx = (x) => pad.l + (x - x0) * sx;
      const ty = (y) => canvas.height - pad.b - (y - y0) * sy;
      series.forEach((ys, i) => {
        ctx.beginPath();
        ys.forEach((y, j) => {
          const X = tx(logT[j]);
          const Y = ty(y);
          if (j === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
        });
        ctx.strokeStyle = colors[i];
        ctx.lineWidth = 1.7;
        ctx.stroke();
      });
      ctx.fillStyle = "#9aa8b5";
      ctx.font = "11px system-ui";
      ctx.fillText("Allan 偏差 (log-log)  X/Y/Z", pad.l, 14);
      return;
    }
    if (c.outlines) {
      const ctx = clearCanvas(canvas);
      const [iw, ih] = c.image_size || [1280, 720];
      const scale = Math.min(canvas.width / iw, canvas.height / ih);
      const ox = (canvas.width - iw * scale) / 2;
      const oy = (canvas.height - ih * scale) / 2;
      ctx.strokeStyle = "rgba(255,255,255,0.15)";
      ctx.strokeRect(ox, oy, iw * scale, ih * scale);
      c.outlines.forEach((poly) => {
        ctx.beginPath();
        poly.forEach((p, i) => {
          const x = ox + p[0] * scale;
          const y = oy + p[1] * scale;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.strokeStyle = "rgba(45,212,191,0.55)";
        ctx.stroke();
      });
      if (c.residuals) {
        c.residuals.forEach((r) => {
          const x = ox + (iw / 2 + r[0] * 40) * scale / (iw / canvas.width * scale || 1);
        });
        // residual scatter near right
        const rx0 = canvas.width - 150;
        const ry0 = 30;
        ctx.fillStyle = "#9aa8b5";
        ctx.font = "11px system-ui";
        ctx.fillText("残差 (px)", rx0, ry0);
        c.residuals.slice(0, 400).forEach((r) => {
          ctx.fillStyle = "rgba(56,189,248,0.7)";
          ctx.fillRect(rx0 + 60 + r[0] * 40, ry0 + 60 + r[1] * 40, 2, 2);
        });
      }
      ctx.fillStyle = "#9aa8b5";
      ctx.font = "11px system-ui";
      ctx.fillText(`棋盘格覆盖 · ${c.outlines.length} 视图`, 16, 18);
      return;
    }
    if (c.cost_curve) {
      drawSeriesXY(
        canvas,
        c.cost_curve.theta_deg,
        [c.cost_curve.cost],
        ["#2dd4bf"],
        [`代价曲线 · 最优 yaw=${c.cost_curve.best_deg.toFixed(2)}°`]
      );
      return;
    }
    if (c.xcorr) {
      drawSeriesXY(
        canvas,
        c.xcorr.lag_ms,
        [c.xcorr.corr],
        ["#38bdf8"],
        [`互相关 · 峰值 ${c.xcorr.peak_ms.toFixed(1)} ms`]
      );
      return;
    }
    if (c.gyro_z) {
      drawSeriesXY(canvas, c.gyro_z.t, [c.gyro_z.dps], ["#fbbf24"], [`陀螺 Z · 零偏 ${c.gyro_z.bias_dps.toFixed(3)} °/s`]);
      return;
    }
    clearCanvas(canvas);
  }

  // ---------------- views ----------------
  function setView(name) {
    state.view = name;
    document.querySelectorAll(".nav-item[data-view]").forEach((el) => {
      el.classList.toggle("is-active", el.dataset.view === name);
    });
    document.querySelectorAll(".view").forEach((el) => {
      el.classList.toggle("is-active", el.id === `view-${name}`);
    });
    $("view-title").textContent = TITLES[name] || name;
  }

  // ---------------- status / overview ----------------
  function renderStatus() {
    const st = state.status;
    if (!st) return;
    $("health-pill").textContent = `健康 ${st.health}`;
    $("ov-platform").textContent = `${st.platform.name}`;
    $("kpi-health").textContent = st.health;
    $("kpi-cal").textContent = `${st.done_count}/${st.supported_count}`;
    $("kpi-applied").textContent = st.applied_count;
    $("kpi-ver").textContent = st.versions;
    $("m-platform").textContent = st.platform.id;
    $("m-health").textContent = st.health;
    $("m-cal").textContent = `${st.done_count}/${st.supported_count}`;
    $("m-applied").textContent = st.applied_count;

    $("ov-cal-list").innerHTML = st.calibrations.map((c) => `
      <div class="cal-item ${c.supported ? "" : "unsupported"}">
        <div>
          <div class="title">${c.label}</div>
          <div class="meta">${c.done ? (c.timestamp || "") + (c.applied ? " · 已应用" : "") + (c.stale ? " · 已过期" : "") : "未执行"}</div>
        </div>
        ${badge(c.verdict)}
      </div>`).join("");

    $("ov-test-list").innerHTML = st.tests.map((t) => `
      <div class="test-item">
        <div style="display:flex;justify-content:space-between;gap:.5rem;align-items:center">
          <strong>${t.name}</strong>
          <span>${badge(t.nominal && t.nominal.verdict)} → ${badge(t.calibrated && t.calibrated.verdict)}</span>
        </div>
        <div class="muted" style="font-size:12px;margin-top:.25rem">
          名义终点 ${(t.nominal && t.nominal.pos != null) ? t.nominal.pos.toFixed(3) + " m" : "—"}
          · 标定后 ${(t.calibrated && t.calibrated.pos != null) ? t.calibrated.pos.toFixed(3) + " m" : "—"}
        </div>
      </div>`).join("");

    $("test-list").innerHTML = $("ov-test-list").innerHTML;

    $("ov-events").innerHTML = (st.events || []).length
      ? st.events.map((e) => `<div class="event-item"><strong>${e.type}</strong> · ${e.summary}<br><span class="mono">${e.ts}</span></div>`).join("")
      : '<div class="muted">暂无事件</div>';

    // calibration list for calib view
    $("cal-list").innerHTML = st.calibrations.map((c) => `
      <div class="cal-item ${c.kind === state.selectedKind ? "is-active" : ""} ${c.supported ? "" : "unsupported"}"
           data-kind="${c.kind}" data-supported="${c.supported}">
        <div>
          <div class="title">${c.label}</div>
          <div class="meta">${c.done ? `${c.score}${c.applied ? " · 已应用" : ""}${c.stale ? " · 过期" : ""}` : (c.supported ? "未执行" : "不适用")}</div>
        </div>
        ${badge(c.verdict)}
      </div>`).join("");

    document.querySelectorAll("#cal-list .cal-item").forEach((el) => {
      el.addEventListener("click", () => {
        if (el.dataset.supported === "false") return;
        state.selectedKind = el.dataset.kind;
        renderCalibrationDetail();
        renderStatus();
      });
    });
  }

  async function refreshStatus() {
    state.status = await api(`/api/platforms/${state.pid}/status`);
    renderStatus();
    renderCalibrationDetail();
  }

  // ---------------- modeling ----------------
  function buildSpecForm(spec) {
    const form = $("spec-form");
    form.innerHTML = SPEC_FIELDS.map(([key, label, type, options]) => {
      if (type === "select") {
        const opts = options.map(([v, t]) => `<option value="${v}" ${spec[key] === v ? "selected" : ""}>${t}</option>`).join("");
        return `<div class="form-field"><label>${label}</label><select data-key="${key}">${opts}</select></div>`;
      }
      return `<div class="form-field"><label>${label}</label><input data-key="${key}" type="${type}" step="any" value="${spec[key]}" /></div>`;
    }).join("");
  }

  function readSpecForm() {
    const data = { ...state.platform.spec };
    $("spec-form").querySelectorAll("[data-key]").forEach((el) => {
      const k = el.dataset.key;
      data[k] = el.type === "number" ? Number(el.value) : el.value;
    });
    return data;
  }

  function renderDerived(derived) {
    $("derived-label").textContent = derived.chassis_label || "--";
    const rows = [
      ["编码器分辨率", `${derived.tick_resolution_mm} mm/tick`],
      ["轮周长", `${derived.wheel_circumference_m} m`],
      ["最大轮速", `${derived.max_wheel_rpm} rpm`],
      ["最小转弯半径", `${derived.min_turn_radius_m} m`],
      ["可原地转向", derived.turn_in_place ? "是" : "否"],
      ["全向移动", derived.omnidirectional ? "是" : "否"],
      ["足迹半径", `${derived.footprint_radius_m} m`],
      ["惯量 Izz", `${derived.inertia_z_kgm2} kg·m²`],
      ["制动距离", `${derived.stop_distance_m} m`],
      ["1% 轮径差 → 5m 航向", `${derived.sensitivity.radius_mismatch_1pct_heading_deg_5m}°`],
      ["1% 轮距误差 → 360°", `${derived.sensitivity.track_error_1pct_spin360_deg}°`],
    ];
    $("derived-kv").innerHTML = rows.map(([k, v]) =>
      `<div class="kv-row"><span class="kv-k">${k}</span><span class="kv-v mono">${v}</span></div>`
    ).join("");
  }

  async function loadPlatform() {
    state.platform = await api(`/api/platforms/${state.pid}`);
    buildSpecForm(state.platform.spec);
    renderDerived(state.platform.derived);
    $("sensor-chips").innerHTML = state.platform.spec.sensors.map((s) =>
      `<span class="chip">${s.name} · ${s.kind} (${s.x.toFixed(2)}, ${s.y.toFixed(2)}, ${s.yaw_deg.toFixed(1)}°)</span>`
    ).join("");
    $("btn-open-report").href = `/report/${state.pid}`;
    renderVersions();
  }

  function renderVersions() {
    const vers = (state.platform && state.platform.versions) || [];
    $("version-list").innerHTML = vers.slice().reverse().map((v) =>
      `<tr><td class="mono">${v.version}</td><td class="mono">${v.created_at}</td><td>${v.note}</td></tr>`
    ).join("") || `<tr><td colspan="3" class="muted">暂无版本</td></tr>`;
  }

  // ---------------- calibration detail ----------------
  function renderCalibrationDetail() {
    const kind = state.selectedKind;
    const r = (state.status && state.calibrations && state.calibrations[kind]) || null;
    // prefer live store
    const result = state.calibrations[kind] || r;
    // if only summary from status, try fetch later; for now use stored full result
    const full = state.calibrations[kind];
    $("cal-title").textContent = (state.meta && state.meta.kinds.find((k) => k.kind === kind)?.label) || "标定结果";
    if (!full) {
      $("cal-verdict").className = "badge na";
      $("cal-verdict").textContent = "未执行";
      $("cal-summary").textContent = "尚未标定";
      $("cal-summary").className = "summary-box muted";
      $("cal-params").innerHTML = "";
      $("cal-checks").innerHTML = "";
      clearCanvas($("cal-canvas"));
      return;
    }
    $("cal-verdict").className = `badge ${full.verdict}`;
    $("cal-verdict").textContent = ({ pass: "合格", warn: "风险", fail: "不合格" })[full.verdict];
    $("cal-summary").textContent = full.summary;
    $("cal-summary").className = "summary-box";
    $("cal-params").innerHTML = full.params.map((p) => `
      <tr>
        <td>${p.label}</td>
        <td class="mono">${p.value} ${p.unit}</td>
        <td class="mono">${p.truth == null ? "—" : p.truth}</td>
        <td class="mono">${p.std == null ? "—" : p.std}</td>
        <td class="mono">${p.error_pct == null ? "—" : p.error_pct.toFixed(3) + "%"}</td>
      </tr>`).join("");
    $("cal-checks").innerHTML = full.checks.map((c) => `
      <tr>
        <td>${c.name}${c.sim_only ? ' <span class="muted">(仿真)</span>' : ""}</td>
        <td class="mono">${c.value} ${c.unit}</td>
        <td class="mono">≤ ${c.threshold}</td>
        <td class="${c.ok ? "ok" : "bad"}">${c.ok ? "通过" : "未通过"}</td>
      </tr>`).join("");
    drawCalibrationCharts(full);
    $("m-last").textContent = full.verdict.toUpperCase();
  }

  // ---------------- testing ----------------
  function renderCompare(comp) {
    state.lastCompare = comp;
    const nom = comp.nominal;
    const cal = comp.calibrated;
    $("test-verdict").className = `badge ${cal.verdict}`;
    $("test-verdict").textContent = ({ pass: "标定后合格", warn: "风险", fail: "不合格" })[cal.verdict];
    $("test-metrics").innerHTML = nom.metrics.map((m, i) => {
      const b = cal.metrics[i];
      const thr = m.threshold == null ? "—" : `≤ ${m.threshold}`;
      const cell = (x) => x ? `<span class="mono ${x.ok ? "ok" : "bad"}">${x.value}</span>` : "—";
      return `<tr><td>${m.label} (${m.unit})</td><td>${cell(m)}</td><td>${cell(b)}</td><td class="mono">${thr}</td></tr>`;
    }).join("");
    drawPaths($("test-canvas"), [
      { path: nom.paths.ideal, color: "#e8edf3", dash: [5, 4], label: "理想", width: 1.4 },
      { path: nom.paths.gt, color: "#fbbf24", label: "名义实际" },
      { path: cal.paths.gt, color: "#2dd4bf", label: "标定后实际" },
      { path: cal.paths.odo, color: "#38bdf8", dash: [3, 3], label: "标定后里程计", width: 1.4 },
    ]);
    $("m-last").textContent = cal.verdict.toUpperCase();
  }

  function renderSingleTest(res, side) {
    const other = state.lastCompare && state.lastCompare[side === "nominal" ? "calibrated" : "nominal"];
    const comp = {
      nominal: side === "nominal" ? res : (other || res),
      calibrated: side === "calibrated" ? res : (other || res),
    };
    // if only one side, still show it
    if (!other) {
      $("test-verdict").className = `badge ${res.verdict}`;
      $("test-verdict").textContent = res.verdict.toUpperCase();
      $("test-metrics").innerHTML = res.metrics.map((m) => {
        const thr = m.threshold == null ? "—" : `≤ ${m.threshold}`;
        const a = side === "nominal" ? m : null;
        const b = side === "calibrated" ? m : null;
        const cell = (x) => x ? `<span class="mono ${x.ok ? "ok" : "bad"}">${x.value}</span>` : "—";
        return `<tr><td>${m.label} (${m.unit})</td><td>${cell(a)}</td><td>${cell(b)}</td><td class="mono">${thr}</td></tr>`;
      }).join("");
      drawPaths($("test-canvas"), [
        { path: res.paths.ideal, color: "#e8edf3", dash: [5, 4], label: "理想", width: 1.4 },
        { path: res.paths.gt, color: side === "nominal" ? "#fbbf24" : "#2dd4bf", label: "实际轨迹" },
        { path: res.paths.odo, color: "#38bdf8", dash: [3, 3], label: "里程计", width: 1.4 },
      ]);
    } else {
      renderCompare(comp);
    }
    $("m-last").textContent = res.verdict.toUpperCase();
  }

  // ---------------- diagnosis / report ----------------
  async function refreshDiagnosis() {
    const list = await api(`/api/platforms/${state.pid}/diagnosis`);
    if (!list.length) {
      $("findings").innerHTML = '<div class="muted">暂无结果</div>';
      return;
    }
    const levelText = { error: "严重", warn: "警告", info: "信息", ok: "正常" };
    $("findings").innerHTML = list.map((f) => `
      <div class="finding ${f.level}">
        <b>${f.source} · ${f.title}</b>
        <p>${f.detail}</p>
        <small>${f.action}</small>
      </div>`).join("");
  }

  // ---------------- websocket live ----------------
  function activeLiveCanvas() {
    return state.liveTarget === "demo" ? $("demo-canvas") : $("test-canvas");
  }

  function finishLiveWaiter(err, metrics) {
    const waiter = state.liveWaiter;
    state.liveWaiter = null;
    if (!waiter) return;
    if (err) waiter.reject(err);
    else waiter.resolve(metrics || null);
  }

  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    state.ws = ws;
    ws.onopen = () => $("ws-dot").classList.add("connected");
    ws.onclose = () => {
      $("ws-dot").classList.remove("connected");
      finishLiveWaiter(new Error("WebSocket 断开"));
      setTimeout(connectWs, 1500);
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "start") {
        state.live = { ideal: msg.ideal || [], gt: [], odo: [], running: true };
        if ($("live-tag")) $("live-tag").textContent = "streaming";
      } else if (msg.type === "frame") {
        state.live.gt.push(msg.gt.slice(0, 2));
        state.live.odo.push(msg.odo.slice(0, 2));
        if ($("live-t")) {
          $("live-t").textContent = `${msg.t.toFixed(2)}s`;
          $("live-v").textContent = `${msg.v.toFixed(2)}`;
          $("live-w").textContent = `${msg.w.toFixed(2)}`;
          $("live-gyro").textContent = `${msg.gyro_dps.toFixed(2)}`;
        }
        if (state.live.gt.length % 2 === 0) {
          drawPaths(activeLiveCanvas(), [
            { path: state.live.ideal, color: "#e8edf3", dash: [5, 4], label: "理想", width: 1.3 },
            { path: state.live.gt, color: "#2dd4bf", label: "真值" },
            { path: state.live.odo, color: "#38bdf8", dash: [3, 3], label: "里程计", width: 1.3 },
          ]);
        }
      } else if (msg.type === "done") {
        state.live.running = false;
        if ($("live-tag")) $("live-tag").textContent = "done";
        finishLiveWaiter(null, msg.metrics);
      } else if (msg.type === "error") {
        if ($("live-tag")) $("live-tag").textContent = "error";
        finishLiveWaiter(new Error(msg.detail || "遥测失败"));
        if (!state.demoRunning) toast(msg.detail, true);
      } else if (msg.type === "stopped") {
        if ($("live-tag")) $("live-tag").textContent = "stopped";
        finishLiveWaiter(null, null);
      }
    };
  }

  function playLive(caseName, condition, speed) {
    return new Promise((resolve, reject) => {
      if (!state.ws || state.ws.readyState !== 1) {
        reject(new Error("实时通道未连接"));
        return;
      }
      if (state.liveWaiter) {
        try { state.ws.send(JSON.stringify({ type: "stop" })); } catch (_) { /* ignore */ }
        finishLiveWaiter(null, null);
      }
      state.liveWaiter = { resolve, reject };
      state.ws.send(JSON.stringify({
        type: "start",
        platform_id: state.pid,
        case: caseName,
        condition,
        speed: speed || 5,
        settings: settings(),
      }));
    });
  }

  function sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
  }

  // ---------------- demo stage ----------------
  function setDemoCaption(text, phase) {
    if ($("demo-caption")) $("demo-caption").textContent = text;
    if ($("demo-phase") && phase) $("demo-phase").textContent = phase;
  }

  function pushDemoChip(label, cls) {
    const box = $("demo-timeline");
    if (!box) return null;
    const chip = document.createElement("span");
    chip.className = `demo-chip ${cls || "is-run"}`;
    chip.textContent = label;
    box.appendChild(chip);
    box.scrollTop = box.scrollHeight;
    return chip;
  }

  function markDemoChip(chip, cls, label) {
    if (!chip) return;
    chip.className = `demo-chip ${cls}`;
    if (label) chip.textContent = label;
  }

  function drawCompareOnDemo(nom, cal) {
    drawPaths($("demo-canvas"), [
      { path: nom.paths.ideal, color: "#e8edf3", dash: [5, 4], label: "理想", width: 1.4 },
      { path: nom.paths.gt, color: "#fbbf24", label: "名义实际" },
      { path: cal.paths.gt, color: "#2dd4bf", label: "标定后实际" },
      { path: cal.paths.odo, color: "#38bdf8", dash: [3, 3], label: "标定后里程计", width: 1.3 },
    ]);
  }

  // ---------------- actions ----------------
  function scenarioBusyButtons() {
    return [
      $("btn-run-scenario"),
      $("btn-demo"),
      $("btn-demo-main"),
      ...document.querySelectorAll(".nav-scenario, .scenario-card"),
    ].filter(Boolean);
  }

  async function withBusy(btn, fn) {
    const uniq = [...new Set([btn, ...scenarioBusyButtons()].filter(Boolean))];
    uniq.forEach((b) => { b.disabled = true; });
    try {
      await fn();
    } catch (err) {
      console.error(err);
      toast(err.message || String(err), true);
    } finally {
      uniq.forEach((b) => { b.disabled = false; });
      syncScenarioSelection();
    }
  }

  async function ensureDiffPlatform(silent) {
    if (state.pid === "MCT-D1") return;
    const sel = $("platform-select");
    if (sel) sel.value = "MCT-D1";
    state.pid = "MCT-D1";
    state.calibrations = {};
    state.tests = {};
    state.lastCompare = null;
    await loadPlatform();
    await refreshStatus();
  }

  function renderScenarioCards() {
    const box = $("scenario-cards");
    if (!box) return;
    box.innerHTML = SCENARIOS.map((sc) => `
      <button type="button" class="scenario-card ${state.selectedScenario === sc.id ? "is-active" : ""}" data-scenario="${sc.id}">
        <div class="sc-title">${sc.title}</div>
        <div class="sc-desc">${sc.desc}</div>
      </button>`).join("");
    box.querySelectorAll(".scenario-card").forEach((el) => {
      el.addEventListener("click", () => selectScenario(el.dataset.scenario));
    });
  }

  function syncScenarioSelection() {
    document.querySelectorAll(".nav-scenario").forEach((el) => {
      el.classList.toggle("is-active", el.dataset.scenario === state.selectedScenario);
      el.classList.toggle("is-playing", false);
    });
    document.querySelectorAll(".scenario-card").forEach((el) => {
      el.classList.toggle("is-active", el.dataset.scenario === state.selectedScenario);
    });
    const sc = SCENARIOS.find((x) => x.id === state.selectedScenario);
    const runBtn = $("btn-run-scenario");
    if (runBtn && sc) {
      runBtn.disabled = false;
      runBtn.textContent = sc.id === "report" ? "打开报告" : "运行";
    }
  }

  function selectScenario(id, autoPlay) {
    const sc = SCENARIOS.find((x) => x.id === id);
    if (!sc) return;
    state.selectedScenario = id;
    setView("overview");
    syncScenarioSelection();
    setDemoCaption(sc.desc, sc.title);
    if (autoPlay) runSelectedScenario();
  }

  async function runMotionCase(caseName, condition, phaseLabel) {
    const chip = pushDemoChip(`${phaseLabel}·${CASE_LABEL[caseName]}`, "is-run");
    setDemoCaption(`${CASE_LABEL[caseName]} · ${phaseLabel}`, phaseLabel);
    try {
      await playLive(caseName, condition, caseName === "figure8" ? 7 : 6);
    } catch (err) {
      console.warn(err);
    }
    const res = await api(`/api/platforms/${state.pid}/tests/run`, {
      method: "POST",
      body: JSON.stringify({
        case: caseName,
        condition,
        repeats: 1,
        settings: settings(),
      }),
    });
    state.tests[`${caseName}:${condition}`] = res;
    markDemoChip(
      chip,
      res.verdict === "pass" ? "is-pass" : "is-fail",
      `${phaseLabel}·${CASE_LABEL[caseName]} · ${res.verdict.toUpperCase()}`
    );
    return res;
  }

  async function runCalibKind(kind, apply) {
    const label = (state.meta && state.meta.kinds.find((k) => k.kind === kind)?.label) || kind;
    const chip = pushDemoChip(label, "is-run");
    setDemoCaption(label, label);
    const res = await api(`/api/platforms/${state.pid}/calibration/${kind}/run`, {
      method: "POST",
      body: JSON.stringify(settings()),
    });
    state.calibrations[kind] = res;
    state.selectedKind = kind;
    drawCalibrationCharts(res, $("demo-canvas"));
    if (apply && res.verdict !== "fail") {
      await api(`/api/platforms/${state.pid}/calibration/${kind}/apply`, {
        method: "POST",
        body: "{}",
      });
      await loadPlatform();
    }
    markDemoChip(
      chip,
      res.verdict === "pass" ? "is-pass" : (res.verdict === "warn" ? "is-warn" : "is-fail"),
      `${label} · ${res.verdict.toUpperCase()} · ${res.score}分`
    );
    setDemoCaption(`${label}：${res.summary}`, label);
    await refreshStatus();
    return res;
  }

  async function beginScenario(sc) {
    state.demoRunning = true;
    state.liveTarget = "demo";
    setView("overview");
    document.querySelectorAll(".nav-scenario").forEach((el) => {
      el.classList.toggle("is-playing", el.dataset.scenario === sc.id);
    });
    if (sc.needDiff) await ensureDiffPlatform(true);
    $("demo-timeline").innerHTML = "";
    clearCanvas($("demo-canvas"));
    setDemoCaption(sc.desc, sc.title);
  }

  async function finishScenario(sc, summary) {
    await refreshStatus();
    await refreshDiagnosis();
    setDemoCaption(summary, "完成");
    pushDemoChip("完成", "is-pass");
  }

  async function scenarioBaseline() {
    const sc = SCENARIOS.find((x) => x.id === "baseline");
    await beginScenario(sc);
    const straight = await runMotionCase("straight", "nominal", "基线");
    drawPaths($("demo-canvas"), [
      { path: straight.paths.ideal, color: "#e8edf3", dash: [5, 4], label: "理想", width: 1.4 },
      { path: straight.paths.gt, color: "#fbbf24", label: "名义实际" },
      { path: straight.paths.odo, color: "#f87171", dash: [3, 3], label: "名义里程计", width: 1.3 },
    ]);
    await sleep(400);
    const square = await runMotionCase("square", "nominal", "基线");
    drawPaths($("demo-canvas"), [
      { path: square.paths.ideal, color: "#e8edf3", dash: [5, 4], label: "理想", width: 1.4 },
      { path: square.paths.gt, color: "#fbbf24", label: "名义实际" },
      { path: square.paths.odo, color: "#f87171", dash: [3, 3], label: "名义里程计", width: 1.3 },
    ]);
    const pos = square.metrics.find((m) => m.key === "exec_pos_err_m");
    await finishScenario(sc, `方形终点误差 ${pos ? pos.value : "--"} m`);
  }

  async function scenarioOdometry() {
    const sc = SCENARIOS.find((x) => x.id === "odometry");
    await beginScenario(sc);
    const before = await runMotionCase("straight", "nominal", "标定前");
    await runCalibKind("odometry", true);
    await sleep(300);
    const after = await runMotionCase("straight", "calibrated", "标定后");
    drawCompareOnDemo(before, after);
    renderCompare({ nominal: before, calibrated: after });
    const a = before.metrics[0].value;
    const b = after.metrics[0].value;
    await finishScenario(sc, `直行终点误差 ${a} m → ${b} m`);
  }

  async function scenarioImu() {
    const sc = SCENARIOS.find((x) => x.id === "imu");
    await beginScenario(sc);
    const res = await runCalibKind("imu", true);
    await finishScenario(sc, `${res.verdict.toUpperCase()} · ${res.score}`);
  }

  async function scenarioCamera() {
    const sc = SCENARIOS.find((x) => x.id === "camera");
    await beginScenario(sc);
    const res = await runCalibKind("camera", true);
    await finishScenario(sc, `${res.verdict.toUpperCase()} · ${res.score}`);
  }

  async function scenarioExtrinsic() {
    const sc = SCENARIOS.find((x) => x.id === "extrinsic");
    await beginScenario(sc);
    await runCalibKind("extrinsic_lidar", true);
    await sleep(300);
    const cam = await runCalibKind("extrinsic_camera", true);
    await finishScenario(sc, `${cam.verdict.toUpperCase()} · ${cam.score}`);
  }

  async function scenarioTimesync() {
    const sc = SCENARIOS.find((x) => x.id === "timesync");
    await beginScenario(sc);
    const res = await runCalibKind("timesync", true);
    await finishScenario(sc, `${res.verdict.toUpperCase()} · ${res.score}`);
  }

  async function scenarioAcceptance() {
    const sc = SCENARIOS.find((x) => x.id === "acceptance");
    await beginScenario(sc);
    if (!((state.platform && state.platform.applied && state.platform.applied.odometry))) {
      setDemoCaption("准备里程计参数", "验收");
      await runCalibKind("odometry", true);
    }
    const nomSq = await runMotionCase("square", "nominal", "标定前");
    const calSq = await runMotionCase("square", "calibrated", "标定后");
    drawCompareOnDemo(nomSq, calSq);
    await sleep(300);
    const nom8 = await runMotionCase("figure8", "nominal", "标定前");
    const cal8 = await runMotionCase("figure8", "calibrated", "标定后");
    drawCompareOnDemo(nom8, cal8);
    renderCompare({ nominal: nomSq, calibrated: calSq });
    await finishScenario(
      sc,
      `方形 ${nomSq.verdict.toUpperCase()} → ${calSq.verdict.toUpperCase()} · 8字 ${nom8.verdict.toUpperCase()} → ${cal8.verdict.toUpperCase()}`
    );
  }

  async function scenarioReport() {
    setView("report");
    setDemoCaption("验收报告与参数导出", "报告");
    window.open(`/report/${state.pid}`, "_blank", "noopener");
    pushDemoChip("报告", "is-pass");
  }

  async function runSelectedScenario() {
    const id = state.selectedScenario;
    const sc = SCENARIOS.find((x) => x.id === id);
    if (!sc) return;
    const runner = {
      baseline: scenarioBaseline,
      odometry: scenarioOdometry,
      imu: scenarioImu,
      camera: scenarioCamera,
      extrinsic: scenarioExtrinsic,
      timesync: scenarioTimesync,
      acceptance: scenarioAcceptance,
      report: scenarioReport,
    }[id];
    if (!runner) return;

    await withBusy($("btn-run-scenario"), async () => {
      try {
        await runner();
      } finally {
        state.demoRunning = false;
        state.liveTarget = "test";
        document.querySelectorAll(".nav-scenario").forEach((el) => el.classList.remove("is-playing"));
      }
    });
  }

  async function runFullPipeline() {
    await withBusy($("btn-demo-main"), async () => {
      for (const sc of SCENARIOS) {
        if (sc.id === "report") continue;
        state.selectedScenario = sc.id;
        syncScenarioSelection();
        if (sc.id === "baseline") await scenarioBaseline();
        else if (sc.id === "odometry") await scenarioOdometry();
        else if (sc.id === "imu") await scenarioImu();
        else if (sc.id === "camera") await scenarioCamera();
        else if (sc.id === "extrinsic") await scenarioExtrinsic();
        else if (sc.id === "timesync") await scenarioTimesync();
        else if (sc.id === "acceptance") await scenarioAcceptance();
        await sleep(200);
      }
      state.demoRunning = false;
      state.liveTarget = "test";
      setDemoCaption("全部场景已完成", "完成");
    });
  }

  function bind() {
    document.querySelectorAll(".nav-item[data-view]").forEach((el) => {
      el.addEventListener("click", () => setView(el.dataset.view));
    });
    document.querySelectorAll("[data-jump]").forEach((el) => {
      el.addEventListener("click", () => setView(el.dataset.jump));
    });

    $("noise-slider").addEventListener("input", (e) => {
      $("noise-val").textContent = `${Number(e.target.value).toFixed(1)}×`;
    });
    $("slip-slider").addEventListener("input", (e) => {
      $("slip-val").textContent = `${Number(e.target.value).toFixed(2)}%`;
    });

    $("platform-select").addEventListener("change", async (e) => {
      state.pid = e.target.value;
      state.calibrations = {};
      state.tests = {};
      state.lastCompare = null;
      await loadPlatform();
      await refreshStatus();
      state.calibrations = await api(`/api/platforms/${state.pid}/calibration`);
      state.tests = await api(`/api/platforms/${state.pid}/tests`);
      renderCalibrationDetail();
      await refreshDiagnosis();
    });

    $("btn-spec-save").addEventListener("click", () => withBusy($("btn-spec-save"), async () => {
      const data = readSpecForm();
      state.platform = await api(`/api/platforms/${state.pid}`, { method: "PUT", body: JSON.stringify(data) });
      renderDerived(state.platform.derived);
      await refreshStatus();
    }));

    $("btn-spec-reset").addEventListener("click", () => withBusy($("btn-spec-reset"), async () => {
      state.platform = await api(`/api/platforms/${state.pid}/reset-spec`, { method: "POST", body: "{}" });
      buildSpecForm(state.platform.spec);
      renderDerived(state.platform.derived);
    }));

    $("btn-analyze").addEventListener("click", () => withBusy($("btn-analyze"), async () => {
      const body = {
        spec: readSpecForm(),
        v: Number($("ik-v").value),
        w: Number($("ik-w").value),
        vy: Number($("ik-vy").value),
        case: $("preview-case").value,
      };
      const res = await api("/api/model/analyze", { method: "POST", body: JSON.stringify(body) });
      renderDerived(res.derived);
      const ws = res.wheel_speeds;
      const wheels = ws.wheels.map((w) => `${w.name} ${w.rpm} rpm`).join(" · ");
      const steer = (ws.steer || []).map((s) => `${s.name} ${s.deg}°`).join(" · ");
      $("ik-result").className = "summary-box" + (ws.feasible ? "" : " ");
      $("ik-result").innerHTML = `${ws.feasible ? '<span class="ok">指令可达</span>' : '<span class="bad">指令不可达</span>'} · ${ws.note}<br>${wheels}${steer ? "<br>" + steer : ""}<br>轨迹时长 ${res.preview.duration_s.toFixed(1)}s · ${res.preview.reach.notes.join("；")}`;
      drawPaths($("preview-canvas"), [{ path: res.preview.path, color: "#2dd4bf", label: "理想路径" }]);
    }));

    $("btn-cal-run").addEventListener("click", () => withBusy($("btn-cal-run"), async () => {
      const kind = state.selectedKind;
      const res = await api(`/api/platforms/${state.pid}/calibration/${kind}/run`, {
        method: "POST", body: JSON.stringify(settings()),
      });
      state.calibrations[kind] = res;
      await refreshStatus();
      renderCalibrationDetail();
      $("m-last").textContent = res.verdict.toUpperCase();
    }));

    $("btn-cal-apply").addEventListener("click", () => withBusy($("btn-cal-apply"), async () => {
      await api(`/api/platforms/${state.pid}/calibration/${state.selectedKind}/apply`, { method: "POST", body: "{}" });
      await loadPlatform();
      await refreshStatus();
    }));

    $("btn-cal-revoke").addEventListener("click", () => withBusy($("btn-cal-revoke"), async () => {
      await api(`/api/platforms/${state.pid}/calibration/${state.selectedKind}/revoke`, { method: "POST", body: "{}" });
      await loadPlatform();
      await refreshStatus();
    }));

    $("btn-test-nominal").addEventListener("click", () => withBusy($("btn-test-nominal"), async () => {
      const res = await api(`/api/platforms/${state.pid}/tests/run`, {
        method: "POST",
        body: JSON.stringify({
          case: $("test-case").value,
          condition: "nominal",
          repeats: Number($("test-repeats").value) || 1,
          settings: settings(),
        }),
      });
      state.tests[`${res.case}:nominal`] = res;
      renderSingleTest(res, "nominal");
      await refreshStatus();
    }));

    $("btn-test-cal").addEventListener("click", () => withBusy($("btn-test-cal"), async () => {
      const res = await api(`/api/platforms/${state.pid}/tests/run`, {
        method: "POST",
        body: JSON.stringify({
          case: $("test-case").value,
          condition: "calibrated",
          repeats: Number($("test-repeats").value) || 1,
          settings: settings(),
        }),
      });
      state.tests[`${res.case}:calibrated`] = res;
      renderSingleTest(res, "calibrated");
      await refreshStatus();
    }));

    $("btn-test-compare").addEventListener("click", () => withBusy($("btn-test-compare"), async () => {
      const res = await api(`/api/platforms/${state.pid}/tests/compare`, {
        method: "POST",
        body: JSON.stringify({
          case: $("test-case").value,
          repeats: Number($("test-repeats").value) || 1,
          settings: settings(),
        }),
      });
      state.tests[`${res.nominal.case}:nominal`] = res.nominal;
      state.tests[`${res.calibrated.case}:calibrated`] = res.calibrated;
      renderCompare(res);
      await refreshStatus();
    }));

    $("btn-live-start").addEventListener("click", () => {
      if (!state.ws || state.ws.readyState !== 1) {
        toast("实时通道未连接", true);
        return;
      }
      state.liveTarget = "test";
      setView("testing");
      playLive(
        $("test-case").value,
        "odometry" in ((state.platform && state.platform.applied) || {}) ? "calibrated" : "nominal",
        4
      ).catch((err) => toast(err.message, true));
    });

    $("btn-live-stop").addEventListener("click", () => {
      if (state.ws && state.ws.readyState === 1) state.ws.send(JSON.stringify({ type: "stop" }));
    });

    $("btn-diag-refresh").addEventListener("click", () => refreshDiagnosis().catch((e) => toast(e.message, true)));

    document.querySelectorAll("[data-export]").forEach((btn) => {
      btn.addEventListener("click", () => withBusy(btn, async () => {
        const fmt = btn.dataset.export;
        const text = await fetch(`/api/platforms/${state.pid}/export?fmt=${fmt}`).then((r) => {
          if (!r.ok) return r.json().then((d) => { throw new Error(d.detail || r.statusText); });
          return r.text();
        });
        $("export-fmt").textContent = fmt;
        $("export-preview").textContent = text.slice(0, 12000);
        // also trigger download
        const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `${state.pid}_params.${fmt === "urdf" ? "urdf" : fmt}`;
        a.click();
        URL.revokeObjectURL(a.href);
      }));
    });

    $("btn-save-version").addEventListener("click", () => withBusy($("btn-save-version"), async () => {
      const note = window.prompt("版本说明", "保存") || "保存";
      await api(`/api/platforms/${state.pid}/versions`, { method: "POST", body: JSON.stringify({ note }) });
      await loadPlatform();
      await refreshStatus();
    }));

    document.querySelectorAll(".nav-scenario").forEach((el) => {
      el.addEventListener("click", () => selectScenario(el.dataset.scenario, true));
    });
    $("btn-run-scenario").addEventListener("click", () => runSelectedScenario());
    $("btn-demo").addEventListener("click", () => runFullPipeline());
    $("btn-demo-main").addEventListener("click", () => runFullPipeline());

    $("btn-reset").addEventListener("click", () => withBusy($("btn-reset"), async () => {
      await api(`/api/reset?pid=${encodeURIComponent(state.pid)}`, { method: "POST" });
      state.calibrations = {};
      state.tests = {};
      state.lastCompare = null;
      await loadPlatform();
      await refreshStatus();
      renderCalibrationDetail();
      clearCanvas($("test-canvas"));
      $("findings").innerHTML = '<div class="muted">暂无结果</div>';
      const sc0 = SCENARIOS.find((x) => x.id === state.selectedScenario) || SCENARIOS[0];
      setDemoCaption(sc0.desc, "就绪");
    }));
  }

  async function boot() {
    bind();
    connectWs();
    state.meta = await api("/api/meta");
    $("noise-slider").value = state.meta.defaults.noise_scale;
    $("slip-slider").value = state.meta.defaults.slip_pct;
    $("seed-input").value = state.meta.defaults.seed;
    $("noise-val").textContent = `${Number($("noise-slider").value).toFixed(1)}×`;
    $("slip-val").textContent = `${Number($("slip-slider").value).toFixed(2)}%`;

    state.platforms = await api("/api/platforms");
    $("platform-select").innerHTML = state.platforms.map((p) =>
      `<option value="${p.id}">${p.id} · ${p.chassis_label}</option>`
    ).join("");
    state.pid = state.platforms[0]?.id || "MCT-D1";
    $("platform-select").value = state.pid;

    await loadPlatform();
    await refreshStatus();
    state.calibrations = await api(`/api/platforms/${state.pid}/calibration`);
    state.tests = await api(`/api/platforms/${state.pid}/tests`);
    renderCalibrationDetail();
    await refreshDiagnosis();
    clearCanvas($("preview-canvas"));
    clearCanvas($("cal-canvas"));
    clearCanvas($("test-canvas"));
    if ($("demo-canvas")) clearCanvas($("demo-canvas"));
    renderScenarioCards();
    syncScenarioSelection();
    const sc0 = SCENARIOS.find((x) => x.id === state.selectedScenario) || SCENARIOS[0];
    setDemoCaption(sc0.desc, "就绪");
  }

  boot().catch((err) => {
    console.error(err);
    toast(err.message || "初始化失败", true);
  });
})();
