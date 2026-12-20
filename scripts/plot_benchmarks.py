#!/usr/bin/env python3
"""Generate SVG benchmark charts in docs/img/ from docs/BENCHMARKS.md (or tinyllm --json).

Uses only the Python standard library so CI and local environments never need matplotlib.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple


def _parse_float(cell: str) -> float:
    cleaned = cell.replace("**", "").replace("`", "").strip()
    m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not m:
        raise ValueError(f"cannot parse float from {cell!r}")
    return float(m.group(0))


def _parse_pair(cell: str) -> Tuple[float, float]:
    cleaned = cell.replace("**", "").replace("`", "").strip()
    parts = [p.strip() for p in cleaned.split("/")]
    if len(parts) != 2:
        raise ValueError(f"cannot parse pp/tg pair from {cell!r}")
    return _parse_float(parts[0]), _parse_float(parts[1])


def _extract_table(text: str, heading: str) -> List[List[str]]:
    idx = text.find(heading)
    if idx < 0:
        raise ValueError(f"heading not found: {heading!r}")
    rows: List[List[str]] = []
    in_table = False
    for line in text[idx:].splitlines()[1:]:
        s = line.strip()
        if s.startswith("|"):
            in_table = True
            cols = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cols):
                continue
            rows.append(cols)
        elif in_table:
            break
    if len(rows) < 2:
        raise ValueError(f"expected markdown table under {heading!r}")
    return rows[1:]


def load_benchmarks(md_path: Path) -> Dict[str, object]:
    text = md_path.read_text(encoding="utf-8")

    # 1. Synthetic 125M (--repack vs mmap, 1T) + Real TinyLlama 1.1B (4T)
    repack_rows = _extract_table(text, "### `--repack` vs `mmap`")
    synth = {}
    for cols in repack_rows:
        name = cols[0].split("(")[0].replace("`", "").strip()
        pp_mmap = _parse_float(cols[2])
        pp_repack = pp_mmap if cols[3].strip() in ("—", "-") else _parse_float(cols[3])
        pp_llama = _parse_float(cols[4])
        tg_mmap = _parse_float(cols[5])
        tg_repack = tg_mmap if cols[6].strip() in ("—", "-") else _parse_float(cols[6])
        tg_llama = _parse_float(cols[7])
        synth[name] = {
            "pp_tiny": max(pp_mmap, pp_repack),
            "pp_llama": pp_llama,
            "tg_tiny": max(tg_mmap, tg_repack),
            "tg_llama": tg_llama,
        }

    # TinyLlama Q4_0 4T (--repack note & 4T scaling table) and Q8_0 4T (mmap)
    q8_real_rows = _extract_table(text, "Default stays pure mmap")
    q8_tiny_pp, q8_tiny_tg = _parse_pair(q8_real_rows[0][1])
    q8_llama_pp, q8_llama_tg = _parse_pair(q8_real_rows[0][3])

    # 2. Long context 4k (--ctx 8192, 125M Q4_0, 4T)
    lc_rows = _extract_table(text, "### Long context")
    long_ctx = []
    for cols in lc_rows:
        label = (
            cols[0]
            .replace("`", "")
            .replace("F32 KV (before blocked softmax)", "F32 KV (unblocked)")
            .replace("F32 KV (blocked 64-key online softmax)", "F32 KV (blocked)")
            .replace("--kv-f16 (blocked + AVX2 axpy_f16)", "--kv-f16 (AVX2)")
        )
        kv_mib = cols[1].split("(")[0].strip()
        pp = _parse_float(cols[2])
        tg = _parse_float(cols[3])
        lpp, ltg = _parse_pair(cols[4])
        long_ctx.append({"label": label, "kv": kv_mib, "pp": pp, "tg": tg, "lpp": lpp, "ltg": ltg})

    # 3. Thread scaling (1, 2, 4, 8)
    ts_rows = _extract_table(text, "### Thread scaling")
    scaling = []
    for cols in ts_rows:
        t = int(_parse_float(cols[0]))
        s_pp, s_tg = _parse_pair(cols[1])
        sl_pp, sl_tg = _parse_pair(cols[2])
        r_pp, r_tg = _parse_pair(cols[4])
        rl_pp, rl_tg = _parse_pair(cols[5])
        scaling.append(
            {
                "threads": t,
                "s_tiny_pp": s_pp,
                "s_tiny_tg": s_tg,
                "s_llama_pp": sl_pp,
                "s_llama_tg": sl_tg,
                "r_tiny_pp": r_pp,
                "r_tiny_tg": r_tg,
                "r_llama_pp": rl_pp,
                "r_llama_tg": rl_tg,
            }
        )

    t4 = next(x for x in scaling if x["threads"] == 4)
    comparison = [
        ("125M Q8_0 (1T)", synth["Q8_0"]["pp_tiny"], synth["Q8_0"]["pp_llama"], synth["Q8_0"]["tg_tiny"], synth["Q8_0"]["tg_llama"]),
        ("125M Q4_0 (1T)", synth["Q4_0"]["pp_tiny"], synth["Q4_0"]["pp_llama"], synth["Q4_0"]["tg_tiny"], synth["Q4_0"]["tg_llama"]),
        ("125M Q4_K_M (1T)", synth["Q4_K_M"]["pp_tiny"], synth["Q4_K_M"]["pp_llama"], synth["Q4_K_M"]["tg_tiny"], synth["Q4_K_M"]["tg_llama"]),
        ("TinyLlama Q8_0 (4T)", q8_tiny_pp, q8_llama_pp, q8_tiny_tg, q8_llama_tg),
        ("TinyLlama Q4_0 (4T)", t4["r_tiny_pp"], t4["r_llama_pp"], t4["r_tiny_tg"], t4["r_llama_tg"]),
    ]

    return {"comparison": comparison, "long_ctx": long_ctx, "scaling": scaling}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_header(width: int, height: int, title: str, subtitle: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{esc(title)}">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #0f172a; }',
        "    .title { font-size: 17px; font-weight: 700; }",
        "    .sub { font-size: 12px; fill: #475569; }",
        "    .panel { font-size: 13.5px; font-weight: 600; fill: #1e293b; }",
        "    .tick { font-size: 11px; fill: #64748b; }",
        "    .label { font-size: 11.5px; fill: #1e293b; }",
        "    .val { font-size: 10.5px; font-weight: 600; fill: #0f172a; }",
        "    .grid { stroke: #e2e8f0; stroke-width: 1; }",
        "    .axis { stroke: #94a3b8; stroke-width: 1.2; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        f'  <text x="24" y="32" class="title">{esc(title)}</text>',
        f'  <text x="24" y="51" class="sub">{esc(subtitle)}</text>',
    ]


def draw_grouped_bar_panel(
    lines: List[str],
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    panel_title: str,
    rows: List[Tuple[str, float, float]],
    unit: str,
    tiny_color: str = "#2563eb",
    llama_color: str = "#94a3b8",
    lbl_w: float = 148.0,
) -> None:
    lines.append(f'  <text x="{x0}" y="{y0 - 12}" class="panel">{esc(panel_title)}</text>')
    max_v = max(max(a, b) for _, a, b in rows) * 1.12
    # Nice step
    step = 200 if max_v > 600 else (100 if max_v > 300 else (50 if max_v > 120 else 25))
    top_tick = int((max_v + step - 1) // step) * step

    gx0 = x0 + lbl_w
    gw = pw - lbl_w - 78.0
    tick_val = 0
    while tick_val <= top_tick:
        gx = gx0 + (tick_val / top_tick) * gw
        lines.append(f'  <line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0 + ph}" class="grid"/>')
        lines.append(f'  <text x="{gx:.1f}" y="{y0 + ph + 15}" text-anchor="middle" class="tick">{tick_val}</text>')
        tick_val += step
    lines.append(f'  <line x1="{gx0:.1f}" y1="{y0}" x2="{gx0:.1f}" y2="{y0 + ph}" class="axis"/>')
    lines.append(f'  <text x="{gx0 + gw / 2:.1f}" y="{y0 + ph + 32}" text-anchor="middle" class="tick">{esc(unit)}</text>')

    row_h = ph / len(rows)
    bar_h = min(14.0, (row_h - 14.0) / 2.0)
    for i, (label, tiny_v, llama_v) in enumerate(rows):
        cy = y0 + i * row_h + row_h * 0.5
        lines.append(f'  <text x="{gx0 - 8:.1f}" y="{cy + 4:.1f}" text-anchor="end" class="label">{esc(label)}</text>')
        w1 = max(2.0, (tiny_v / top_tick) * gw)
        w2 = max(2.0, (llama_v / top_tick) * gw)
        y1 = cy - bar_h - 1.5
        y2 = cy + 1.5
        lines.append(f'  <rect x="{gx0:.1f}" y="{y1:.1f}" width="{w1:.1f}" height="{bar_h:.1f}" rx="3" fill="{tiny_color}"/>')
        lines.append(f'  <rect x="{gx0:.1f}" y="{y2:.1f}" width="{w2:.1f}" height="{bar_h:.1f}" rx="3" fill="{llama_color}"/>')
        pct = (tiny_v / llama_v) * 100.0 if llama_v else 0.0
        lines.append(f'  <text x="{gx0 + w1 + 5:.1f}" y="{y1 + bar_h - 2:.1f}" class="val">{tiny_v:.1f} ({pct:.0f}%)</text>')
        lines.append(f'  <text x="{gx0 + w2 + 5:.1f}" y="{y2 + bar_h - 2:.1f}" class="tick">{llama_v:.1f}</text>')


def write_comparison_svg(data: Dict[str, object], out_path: Path) -> None:
    comp = data["comparison"]
    w, h = 980, 410
    lines = svg_header(
        w,
        h,
        "tinyllm vs llama.cpp: Prefill & Decode Throughput (higher is better)",
        "Windows 11, Intel Core i7-13620H, AVX2 / AVX-VNNI (Q4_0 decode); measurements from docs/BENCHMARKS.md",
    )
    # Legend
    lines.extend([
        '  <rect x="690" y="20" width="12" height="12" rx="2" fill="#2563eb"/>',
        '  <text x="708" y="30" class="label">tinyllm (best rep)</text>',
        '  <rect x="822" y="20" width="12" height="12" rx="2" fill="#94a3b8"/>',
        '  <text x="840" y="30" class="label">llama.cpp (AVX2)</text>',
    ])
    pp_rows = [(name, pp_t, pp_l) for name, pp_t, pp_l, _, _ in comp]
    tg_rows = [(name, tg_t, tg_l) for name, _, _, tg_t, tg_l in comp]
    draw_grouped_bar_panel(lines, 24, 92, 445, 270, "Prompt Processing (pp64)", pp_rows, "tokens / sec")
    draw_grouped_bar_panel(lines, 495, 92, 455, 270, "Token Generation (tg64)", tg_rows, "tokens / sec")
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_long_context_svg(data: Dict[str, object], out_path: Path) -> None:
    rows = data["long_ctx"]
    w, h = 980, 340
    lines = svg_header(
        w,
        h,
        "Long-Context Attention Optimization (pp 4096, tg 64, --ctx 8192)",
        "125M Q4_0, 4 threads, --repack; --kv-f16 halves KV RAM (192 MiB -> 96 MiB) and hits 0.96x pp / 1.23x tg vs llama.cpp",
    )
    lines.extend([
        '  <rect x="690" y="20" width="12" height="12" rx="2" fill="#0d9488"/>',
        '  <text x="708" y="30" class="label">tinyllm</text>',
        '  <rect x="776" y="20" width="12" height="12" rx="2" fill="#94a3b8"/>',
        '  <text x="794" y="30" class="label">llama.cpp (F16 KV)</text>',
    ])
    pp_rows = [(f"{r['label']} [{r['kv']}]", r["pp"], r["lpp"]) for r in rows]
    tg_rows = [(f"{r['label']} [{r['kv']}]", r["tg"], r["ltg"]) for r in rows]
    draw_grouped_bar_panel(lines, 24, 92, 460, 195, "Long Prefill (pp4096)", pp_rows, "tokens / sec", "#0d9488", lbl_w=185.0)
    draw_grouped_bar_panel(lines, 500, 92, 460, 195, "Decode at 4k Context (tg64)", tg_rows, "tokens / sec", "#0d9488", lbl_w=185.0)
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw_line_panel(
    lines: List[str],
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    title: str,
    xs: List[int],
    series: List[Tuple[str, List[float], str, str]],
) -> None:
    lines.append(f'  <text x="{x0}" y="{y0 - 12}" class="panel">{esc(title)}</text>')
    max_y = max(max(vals) for _, vals, _, _ in series) * 1.15
    step = 500 if max_y > 1500 else (100 if max_y > 300 else (50 if max_y > 120 else 10))
    top_y = int((max_y + step - 1) // step) * step

    pad_l = 44.0
    gx0 = x0 + pad_l
    gw = pw - pad_l - 18.0
    tv = 0
    while tv <= top_y:
        gy = y0 + ph - (tv / top_y) * ph
        lines.append(f'  <line x1="{gx0:.1f}" y1="{gy:.1f}" x2="{gx0 + gw:.1f}" y2="{gy:.1f}" class="grid"/>')
        lines.append(f'  <text x="{gx0 - 6:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="tick">{tv}</text>')
        tv += step
    lines.append(f'  <line x1="{gx0:.1f}" y1="{y0 + ph}" x2="{gx0 + gw:.1f}" y2="{y0 + ph}" class="axis"/>')
    lines.append(f'  <line x1="{gx0:.1f}" y1="{y0}" x2="{gx0:.1f}" y2="{y0 + ph}" class="axis"/>')

    coords_x = [gx0 + (i / (len(xs) - 1)) * gw for i in range(len(xs))]
    for cx, t in zip(coords_x, xs):
        lines.append(f'  <text x="{cx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" class="tick">{t}T</text>')

    for _, vals, color, dash in series:
        pts = [(cx, y0 + ph - (v / top_y) * ph) for cx, v in zip(coords_x, vals)]
        pt_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.4"{dash_attr} points="{pt_str}"/>')
        for idx, ((px, py), v) in enumerate(zip(pts, vals)):
            lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{color}"/>')
            if idx == len(pts) - 1 or len(xs) <= 4:
                dy = -8 if dash == "" else 13
                lines.append(f'  <text x="{px:.1f}" y="{py + dy:.1f}" text-anchor="middle" class="val" style="fill:{color}">{v:.1f}</text>')


def write_scaling_svg(data: Dict[str, object], out_path: Path) -> None:
    sc = data["scaling"]
    xs = [r["threads"] for r in sc]
    w, h = 980, 560
    lines = svg_header(
        w,
        h,
        "Multi-Thread Scaling (1 / 2 / 4 / 8 threads, --repack)",
        "Hybrid Intel i7-13620H: decode plateaus past 4 threads at memory bandwidth while prefill scales to 8 threads",
    )
    lines.extend([
        '  <line x1="650" y1="26" x2="674" y2="26" stroke="#2563eb" stroke-width="2.6"/>',
        '  <text x="680" y="30" class="label">tinyllm</text>',
        '  <line x1="742" y1="26" x2="766" y2="26" stroke="#64748b" stroke-width="2.6" stroke-dasharray="5,4"/>',
        '  <text x="772" y="30" class="label">llama.cpp</text>',
    ])

    draw_line_panel(
        lines, 24, 92, 440, 175,
        "125M Q4_0 — Prefill (pp64 tok/s)", xs,
        [("tinyllm", [r["s_tiny_pp"] for r in sc], "#2563eb", ""), ("llama.cpp", [r["s_llama_pp"] for r in sc], "#64748b", "5,4")],
    )
    draw_line_panel(
        lines, 510, 92, 440, 175,
        "125M Q4_0 — Decode (tg64 tok/s)", xs,
        [("tinyllm", [r["s_tiny_tg"] for r in sc], "#2563eb", ""), ("llama.cpp", [r["s_llama_tg"] for r in sc], "#64748b", "5,4")],
    )
    draw_line_panel(
        lines, 24, 336, 440, 175,
        "TinyLlama-1.1B Q4_0 — Prefill (pp64 tok/s)", xs,
        [("tinyllm", [r["r_tiny_pp"] for r in sc], "#2563eb", ""), ("llama.cpp", [r["r_llama_pp"] for r in sc], "#64748b", "5,4")],
    )
    draw_line_panel(
        lines, 510, 336, 440, 175,
        "TinyLlama-1.1B Q4_0 — Decode (tg64 tok/s)", xs,
        [("tinyllm", [r["r_tiny_tg"] for r in sc], "#2563eb", ""), ("llama.cpp", [r["r_llama_tg"] for r in sc], "#64748b", "5,4")],
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks-md", type=Path, default=Path("docs/BENCHMARKS.md"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/img"))
    ap.add_argument("--json", nargs="*", type=Path, default=[], help="Optional tinyllm bench --json summary files to print")
    args = ap.parse_args()

    data = load_benchmarks(args.benchmarks_md)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_comparison_svg(data, args.out_dir / "prefill_decode_comparison.svg")
    write_long_context_svg(data, args.out_dir / "long_context_4k.svg")
    write_scaling_svg(data, args.out_dir / "thread_scaling.svg")

    for jpath in args.json:
        obj = json.loads(jpath.read_text(encoding="utf-8"))
        print(f"loaded {jpath}: pp={obj.get('pp_tok_s')} tg={obj.get('tg_tok_s')}")

    print(f"Wrote 3 SVG charts into {args.out_dir}{os.sep}")


if __name__ == "__main__":
    main()
