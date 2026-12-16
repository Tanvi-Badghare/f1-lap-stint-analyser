"""Print every number quoted in the project report for one saved analysis.

    python tools/report_numbers.py web_data/2026_japan_R_PIA-vs-NOR

Reads bundle.json and the CSVs written by `python -m f1analyser.build_web`. Nothing is computed that is not
already in the bundle, so what this prints is what the website shows.
"""
import json
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
b = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
p, c, m = b["pace"], b["cfg"], b["meta"]
A, B = c["driver_a"], c["driver_b"]
nan = float("nan")

print(f"{m.get('event')} {c['year']} {m.get('session_name')}: {A} vs {B}")
print(f"sign convention: gap = {B} minus {A}; positive = {A} faster\n")

print("PACE (laps paired by lap number and compound)")
print(f"  paired laps:               {p['paired_n']}")
print(f"  median paired gap:         {p['paired_median']:+.3f} s")
print(f"  95% bootstrap CI:          [{p['paired_ci_low']:+.3f}, {p['paired_ci_high']:+.3f}] s")
print(f"  laps won by {A}:           {100 * p['share_laps_A_faster']:.0f}%   (sign-test p = {p['sign_p']:.3f})")
print(f"  clear-air laps:            n={p.get('clear_n')}, median {p.get('clear_median', nan):+.3f} s, "
      f"CI [{p.get('clear_ci_low', nan):+.3f}, {p.get('clear_ci_high', nan):+.3f}]")
print(f"  median without the most extreme lap: {p.get('median_without_most_extreme_lap', nan):+.3f} s")
print(f"  best-lap gap:              {p.get('best_lap_gap', nan):+.3f} s")
print(f"  top-5 mean gap:            {p.get('top5_mean_gap', nan):+.3f} s")
print(f"  unpaired median gap:       {p.get('unpaired_median_gap', nan):+.3f} s "
      f"[{p.get('unpaired_ci_low', nan):+.3f}, {p.get('unpaired_ci_high', nan):+.3f}]")

ex = d / "exclusion_summary.csv"
if ex.exists():
    print("\nLAP CLEANING (laps removed, by reason)")
    print(pd.read_csv(ex).to_string(index=False))

sec = d / "sectors.csv"
if sec.exists():
    print("\nSECTORS (median, B minus A)")
    print(pd.read_csv(sec).to_string(index=False))

ti = b.get("tel_info") or {}
print("\nTELEMETRY")
if not ti:
    print(f"  not available: {m.get('telemetry_note', 'no telemetry in this bundle')}")
else:
    tl = b.get("tel_laps") or {}
    print(f"  laps used:                 {A} lap {tl.get('lap_a')}, {B} lap {tl.get('lap_b')}")
    print(f"  alignment:                 {ti.get('alignment')}")
    print(f"  stale speed samples dropped: {ti.get('stale_speed_samples_dropped')}")
    print(f"  max delta jump over 50 m:  {ti.get('max_delta_jump_50m_s')}")
    print(f"  max implied speed diff:    {ti.get('max_implied_speed_diff_frac')}")
    al = d / "aligned.csv"
    if al.exists():
        a = pd.read_csv(al)
        col = next((x for x in a.columns if x.lower().startswith("delta")), None)
        if col:
            print(f"  final delta (end of lap):  {a[col].iloc[-1]:+.3f} s")