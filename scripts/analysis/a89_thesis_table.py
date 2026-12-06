"""Writes the Ch. 3 comparison table (triage (a) driving methods) from the A89 JSON, for the thesis (2026-11-26).

Written for: the thesis author, to paste as a table. Cells are the draft's verified text cut to short phrases; the full cell and its
sources stay in paper_sensors_compute_2026-11-24.json. Run: py -I scripts/analysis/a89_thesis_table.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config.paths import exp_root  # noqa: E402  (experiment archive, MTHESIS_EXP_ROOT)
import paper_specs_grep as p  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "docs" / "design" / "thesis_ch3_table_2026-11-26.md"
rows = json.load(open(p.ROWS_JSON, encoding="utf-8"))


def short(s, n=70):
    s = re.sub(r"\s+", " ", (s or "").replace("|", "/")).strip()
    s = re.sub(r"\s*\((?:repo|leaderboard[^)]*|fetched[^)]*)\)", "", s)
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def sensors(r):
    parts = []
    if r["cameras"] not in ("not reported", "n/a", ""):
        parts.append(short(r["cameras"], 40))
    if r["lidar"] not in ("not reported", "none", "n/a", ""):
        parts.append("LiDAR: " + short(r["lidar"], 30))
    if r["radar"] not in ("not reported", "none", "n/a", ""):
        parts.append("radar: " + short(r["radar"], 30))
    return "; ".join(parts) or "not reported"


lines = ["# Ch. 3 table: sensors and compute of the driving methods (A89)", "",
         f"Written for: the thesis author (table for Ch. 3). Rows are the {sum(1 for r in rows if r.get('triage') == 'a')} triage (a) driving methods, then the five A88 policies (own measurements, see the note under the table).", "",
         "| Method | Sensors | Params | Training hardware | Training time | Inference | Score (CARLA Bench2Drive / leaderboard) |",
         "|---|---|---|---|---|---|---|"]
for r in rows:
    if r.get("triage") != "a":
        continue
    lines.append(f"| {r['key']} | {sensors(r)} | {short(r['params'], 40)} | {short(r['train_hardware'], 45)} | "
                 f"{short(r['train_time'], 45)} | {short(r['inference_latency'], 40)} | {short(r['benchmark_score'], 50)} |")
# The five A88 policies: our own profiles and closed-loop scores, not paper values. Profile numbers are read from the box-2 JSON in the experiment archive
# (`profile_real_2026-11-26`); the training times are the original runs' telemetry (wall time to epoch 30, original host).
A88_DIR = exp_root() / "profile_real_2026-11-26"
A88 = [
    ("A88 E15 (candidate)", "e15", "1 front RGB camera; encoder from the TF++ release (pretrained there with LiDAR)",
     "not recorded (telemetry not on E:)", "63.4 official (Low render); 67.6 Epic"),
    ("A88 r0ftf", "r0ftf", "1 front RGB camera; same encoder as E15", "1452 s to epoch 30 (original host)", "70.1 (Epic, PID)"),
    ("A88 R1 (seed 0)", "r1", "1 front RGB camera; frozen detector gives 20 object tokens", "2548 s to epoch 30 (original host)",
     "73.15 (Epic, brake); 70.4 (PID)"),
    ("A88 R1 + w4 experts", "r1w4", "as R1; mixture-of-experts waypoint head (16 experts, top-4)", "1912 s to epoch 30 (original host)", "69.7 (Epic, PID)"),
    ("A88 A86 TF++ camera-only", "a86_tfpp_cam", "1 front RGB camera; TF++ planner on the frozen encoder's 9x24 map",
     "1236 s per epoch, 3 epochs (original host)", "65.5 (80 routes, Epic, TF++ controller)"),
]
for label, tag, sensors_txt, train_time, score in A88:
    d = json.load(open(A88_DIR / f"{tag}.json", encoding="utf-8"))
    total = (d["params_trainable"] + d["params_frozen"]) / 1e6
    params = f"{total:.1f} M ({d['params_trainable'] / 1e6:.1f} M trainable, {d['params_frozen'] / 1e6:.1f} M frozen)"
    inf = f"{d['infer_total_ms_p50']:.1f} ms at batch 1 ({d['infer_fps_p50']:.1f} FPS), {d['infer_gflops_per_frame']:.1f} GFLOPs per frame"
    lines.append(f"| {label} | {sensors_txt} | {params} | not recorded (original); profile: 1x RTX 5090 | {train_time} | {inf} | {score} |")

lines += ["", "The table is generated from `paper_sensors_compute_2026-11-24.json` (cells shortened). Leaderboard scores are "
          "leaderboard snapshot values, not paper-text values, where the cell says so. Not reported means no value in the paper text.",
          "",
          "The five A88 rows are our own measurements, not paper values. Their profile numbers come from one RTX 5090 host with the real "
          "checkpoints: FLOPs and parameters hold on any host, the times do not (`docs/ops/2026-11-26_profile_five_policies.md`). Their "
          "scores are our closed-loop Driving Scores on our route sets (the controller is in brackets), not Bench2Drive leaderboard values. "
          "E15 is a candidate checkpoint, unconfirmed."]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("rows:", sum(1 for r in rows if r.get("triage") == "a"), "->", OUT)
