"""标定 / 测试报告生成: 自包含 HTML (黑色主题, 可直接浏览器打印为 PDF)。"""

from __future__ import annotations

import html
import time
from typing import Any

from omnibot_mct import __version__
from omnibot_mct.calibration import ALL_KINDS, KIND_LABELS
from omnibot_mct.testing import TEST_CASES

VERDICT_TEXT = {"pass": "合格", "warn": "有风险", "fail": "不合格"}
LEVEL_TEXT = {"error": "严重", "warn": "警告", "info": "提示", "ok": "正常"}


def esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _fmt(v: Any, digits: int = 5) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def _svg_paths(series: list[tuple[list[list[float]], str, str, str]], w: int = 380, h: int = 280) -> str:
    pts = [p for s in series for p in s[0]]
    if not pts:
        return ""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    span = max(x1 - x0, y1 - y0, 1e-6)
    pad = 24
    scale = min((w - 2 * pad) / span, (h - 2 * pad) / span)
    ox = (w - (x1 - x0) * scale) / 2 - x0 * scale
    oy = (h + (y1 - y0) * scale) / 2 + y0 * scale

    def tr(p: list[float]) -> str:
        return f"{ox + p[0] * scale:.1f},{oy - p[1] * scale:.1f}"

    body = [f'<rect width="{w}" height="{h}" rx="10" fill="#000" stroke="#222"/>']
    for path, color, dash, _label in series:
        d = " ".join(tr(p) for p in path)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="1.8"{extra}/>')
    lx = 14
    for _p, color, _d, label in series:
        body.append(f'<rect x="{lx}" y="{h - 18}" width="10" height="3" fill="{color}"/>')
        body.append(f'<text x="{lx + 14}" y="{h - 13}" font-size="10" fill="#9aa8b5">{esc(label)}</text>')
        lx += 14 + 12 * len(label) + 12
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}">{"".join(body)}</svg>'


def _table(headers: list[str], rows: list[list[str]]) -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def _badge(verdict: str | None) -> str:
    if not verdict:
        return '<span class="b b-na">未执行</span>'
    return f'<span class="b b-{verdict}">{VERDICT_TEXT.get(verdict, verdict)}</span>'


CSS = """
:root{color-scheme:dark}*{box-sizing:border-box}
body{margin:0;background:#000;color:#f4f7fb;font:14px/1.65 "Sora","Noto Sans SC","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:60rem;margin:0 auto;padding:2.5rem 1.5rem 4rem}
h1{font-size:26px;margin:.2rem 0 .3rem}h2{font-size:17px;margin:2.4rem 0 .8rem;padding-bottom:.4rem;border-bottom:1px solid #1d2430}
h3{font-size:14.5px;margin:1.4rem 0 .5rem}.sub{color:#8b98a8;font-size:12.5px}
.eyebrow{color:#38bdf8;letter-spacing:.14em;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:.75rem;margin:1rem 0}
.kpi{border:1px solid #1d2430;border-radius:.8rem;padding:.8rem 1rem;background:#05080c}
.kpi b{display:block;font-size:22px;margin-top:.15rem}.kpi span{color:#8b98a8;font-size:12px}
table{width:100%;border-collapse:collapse;margin:.5rem 0 1rem;font-size:12.5px}
th,td{text-align:left;padding:.4rem .6rem;border-bottom:1px solid #151b24}th{color:#8b98a8;font-weight:500}
td.num{font-family:ui-monospace,Consolas,monospace}.card{border:1px solid #1d2430;border-radius:.9rem;padding:1rem 1.2rem;margin:.9rem 0;background:#05080c}
.b{display:inline-block;padding:.1rem .6rem;border-radius:999px;font-size:11.5px;border:1px solid}
.b-pass{color:#4ade80;border-color:#1f6b3a;background:rgba(74,222,128,.08)}.b-warn{color:#fbbf24;border-color:#7a5a0f;background:rgba(251,191,36,.08)}
.b-fail{color:#f87171;border-color:#7a2a2a;background:rgba(248,113,113,.08)}.b-na{color:#8b98a8;border-color:#2a3340}
.ok{color:#4ade80}.bad{color:#f87171}.two{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
.f{border-left:3px solid #2a3340;padding:.4rem .8rem;margin:.5rem 0}.f.error{border-color:#f87171}.f.warn{border-color:#fbbf24}.f.ok{border-color:#4ade80}.f.info{border-color:#38bdf8}
.f b{display:block}.f small{color:#8b98a8}.foot{margin-top:3rem;color:#6b7785;font-size:12px;border-top:1px solid #1d2430;padding-top:1rem}
.btn{position:fixed;right:1.2rem;top:1.2rem;background:#f4f7fb;color:#000;border:0;border-radius:999px;padding:.5rem 1.1rem;cursor:pointer;font-size:13px}
@media print{body{background:#fff;color:#111}.btn{display:none}.kpi,.card{background:#fff;border-color:#ccc}th,.sub,.kpi span{color:#555}td,th{border-color:#ddd}h2{border-color:#bbb}svg{filter:invert(1) hue-rotate(180deg)}}
"""


def build_report_html(rt: Any, pid: str) -> str:
    rec = rt._rec(pid)
    status = rt.status(pid)
    findings = rt.diagnosis(pid)
    spec = rec.spec
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    cals = rec.calibrations
    all_done = status["done_count"] == status["supported_count"]
    cal_tests = [rec.tests.get(f"{c}:calibrated") for c in TEST_CASES]
    tests_pass = all(t and t["verdict"] == "pass" for t in cal_tests)
    no_fail = all(c["verdict"] != "fail" for c in cals.values())
    if all_done and tests_pass and no_fail:
        conclusion, c_cls = "合格 — 标定完成且标定后全部运动测试达标", "pass"
    elif cals or any(rec.tests.values()):
        conclusion, c_cls = "未完成 / 存在风险 — 请参见下方诊断与建议", "warn"
    else:
        conclusion, c_cls = "尚无数据 — 请先在工作台完成标定与测试", "fail"

    out: list[str] = []
    out.append(f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{esc(spec.id)} 标定与测试报告 · 衡准智测</title>')
    out.append(f"<style>{CSS}</style></head><body><button class='btn' onclick='window.print()'>打印 / 导出 PDF</button><div class='wrap'>")
    out.append('<div class="eyebrow">OmniBot-MCT · 衡准智测</div>')
    out.append(f"<h1>服务机器人移动平台标定与测试报告</h1><div class='sub'>{esc(spec.name)} ({esc(spec.id)}) · 生成时间 {now} · 软件版本 v{__version__}</div>")
    out.append(
        '<div class="grid">'
        f'<div class="kpi"><span>综合健康分</span><b>{status["health"]}</b></div>'
        f'<div class="kpi"><span>标定完成</span><b>{status["done_count"]} / {status["supported_count"]}</b></div>'
        f'<div class="kpi"><span>已应用到平台</span><b>{status["applied_count"]}</b></div>'
        f'<div class="kpi"><span>模型版本数</span><b>{status["versions"]}</b></div></div>'
    )
    out.append(f"<div class='card'><b>验收结论</b>　{_badge(c_cls)}　{esc(conclusion)}</div>")

    # 平台参数
    out.append("<h2>1. 平台模型与参数</h2>")
    odo = rec.applied.get("odometry")
    rows = [
        ["底盘类型", esc(status["platform"]["chassis_label"]), "—"],
        ["左轮半径 (m)", _fmt(spec.wheel_radius_m), _fmt(odo["wheel_radius_left_m"], 6) if odo else "—"],
        ["右轮半径 (m)", _fmt(spec.wheel_radius_m), _fmt(odo["wheel_radius_right_m"], 6) if odo else "—"],
        ["轮距 (m)", _fmt(spec.track_width_m), _fmt(odo["track_width_m"], 6) if odo else "—"],
        ["减速比 / 编码器线数", f"{spec.gear_ratio:g} / {spec.encoder_cpr}", "—"],
        ["整备质量 (kg)", _fmt(spec.mass_kg), "—"],
        ["最大线速度 / 角速度", f"{spec.max_speed_mps:g} m/s / {spec.max_yaw_rate_rps:g} rad/s", "—"],
    ]
    out.append(_table(["参数", "名义值", "标定值"], [[a, f"<span class='num'>{b}</span>", f"<span class='num'>{c}</span>"] for a, b, c in rows]))

    # 标定
    out.append("<h2>2. 传感器标定结果</h2>")
    for kind in ALL_KINDS:
        r = cals.get(kind)
        out.append(f"<div class='card'><h3 style='margin-top:0'>{esc(KIND_LABELS[kind])}　{_badge(r['verdict'] if r else None)}</h3>")
        if not r:
            out.append("<div class='sub'>本项尚未执行。</div></div>")
            continue
        out.append(f"<div class='sub'>{esc(r['timestamp'])} · 质量得分 {r['score']} · 已应用: {'是' if kind in rec.applied else '否'} · 种子 {esc(r.get('settings', {}).get('seed'))}</div>")
        out.append(f"<p>{esc(r['summary'])}</p>")
        prow = []
        for p in r["params"]:
            err = "—" if p["error_pct"] is None else f"{p['error_pct']:+.3f}%"
            prow.append([esc(p["label"]), f"<span class='num'>{_fmt(p['value'])} {esc(p['unit'])}</span>",
                         f"<span class='num'>{_fmt(p['truth'])}</span>", f"<span class='num'>{_fmt(p['std'], 3)}</span>", err])
        out.append(_table(["参数", "估计值", "仿真真值", "1σ", "相对误差"], prow))
        crow = [[esc(c["name"]) + (" <small class='sub'>(仿真)</small>" if c["sim_only"] else ""),
                 f"<span class='num'>{c['value']} {esc(c['unit'])}</span>", f"<span class='num'>≤ {c['threshold']}</span>",
                 f"<span class='{'ok' if c['ok'] else 'bad'}'>{'通过' if c['ok'] else '未通过'}</span>"] for c in r["checks"]]
        out.append(_table(["质量检查", "实测值", "阈值", "结论"], crow))
        out.append("</div>")

    # 测试
    out.append("<h2>3. 运动测试 (标定前后对比)</h2>")
    for case, meta in TEST_CASES.items():
        nom, cal = rec.tests.get(f"{case}:nominal"), rec.tests.get(f"{case}:calibrated")
        out.append(f"<div class='card'><h3 style='margin-top:0'>{esc(meta['name'])}　名义: {_badge(nom['verdict'] if nom else None)}　标定后: {_badge(cal['verdict'] if cal else None)}</h3>")
        out.append(f"<div class='sub'>{esc(meta['desc'])}</div>")
        if not (nom or cal):
            out.append("<div class='sub'>尚未执行。</div></div>")
            continue
        base = nom or cal
        rows = []
        for i, m in enumerate(base["metrics"]):
            a = nom["metrics"][i] if nom else None
            b = cal["metrics"][i] if cal else None
            thr = "—" if m["threshold"] is None else f"≤ {m['threshold']}"

            def cell(x: dict | None) -> str:
                if not x:
                    return "—"
                cls = "ok" if x["ok"] else "bad"
                return f"<span class='num {cls}'>{x['value']}</span>"

            rows.append([esc(m["label"]) + f" ({esc(m['unit'])})", cell(a), cell(b), f"<span class='num'>{thr}</span>"])
        series = []
        if base["paths"]["ideal"]:
            series.append((base["paths"]["ideal"], "#e8edf3", "5 4", "理想路径"))
        if nom:
            series.append((nom["paths"]["gt"], "#fbbf24", "", "名义参数实际轨迹"))
        if cal:
            series.append((cal["paths"]["gt"], "#2dd4bf", "", "标定后实际轨迹"))
        out.append("<div class='two'><div>" + _table(["指标", "名义参数", "标定后", "阈值"], rows) + f"</div><div>{_svg_paths(series)}</div></div></div>")

    # 诊断
    out.append("<h2>4. 诊断与建议</h2>")
    if not findings:
        out.append("<div class='sub'>暂无诊断条目。</div>")
    for f in findings:
        out.append(f"<div class='f {esc(f['level'])}'><b>[{LEVEL_TEXT.get(f['level'], f['level'])}] {esc(f['source'])} · {esc(f['title'])}</b>{esc(f['detail'])}<br><small>建议: {esc(f['action'])}</small></div>")

    # 追溯
    out.append("<h2>5. 版本与追溯</h2>")
    vrows = [[esc(v["version"]), esc(v["created_at"]), esc(v["note"]), f"{len(v.get('calibrated', {}))} 项"] for v in rec.versions]
    out.append(_table(["版本", "时间", "说明", "含标定参数"], vrows))
    erows = [[esc(e["ts"]), esc(e["type"]), esc(e["summary"])] for e in rt.events if e["platform"] in (pid, "*")][-15:]
    out.append(_table(["时间", "类型", "事件"], erows))
    out.append(f"<div class='foot'>OmniBot-MCT 衡准智测 v{__version__} · 数据源: 仿真平台 + 仿真传感器 (实机接入时由真实采集数据替代) · 本报告由系统自动生成。</div></div></body></html>")
    return "".join(out)
