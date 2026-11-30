#!/usr/bin/env python3
"""Effort report: manual vs assisted, from Markr's logged events.

Reads the SQLite DB directly and summarises seconds/image and clicks/image per
mode, plus proposal accept/edit/reject rates. This is the "effort saved" half of
the evaluation. Pure stdlib; if SciPy is present it adds a significance test.

Usage:
    python eval/effort_report.py --db data/annotate.db [--csv out.csv]
"""
import argparse
import sqlite3
import statistics as st
from pathlib import Path


def median_iqr(xs):
    if not xs:
        return (0.0, 0.0, 0.0)
    xs = sorted(xs)
    q1 = st.quantiles(xs, n=4)[0] if len(xs) > 1 else xs[0]
    q3 = st.quantiles(xs, n=4)[2] if len(xs) > 1 else xs[0]
    return (st.median(xs), q1, q3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/annotate.db")
    ap.add_argument("--csv", default="")
    ap.add_argument("--project", type=int, default=None,
                    help="only count events for images in this project (isolates a clean study run)")
    ap.add_argument("--max-secs", type=float, default=0.0,
                    help="drop image_done events longer than this many seconds (image left open); 0 = keep all")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row

    proj_filter = ""
    params = []
    if args.project is not None:
        proj_filter = (" AND e.image_id IN (SELECT id FROM images WHERE project_id=?)")
        params = [args.project]

    per_image = conn.execute(
        "SELECT e.image_id AS image_id, e.mode AS mode, (e.t_end - e.t_start) AS secs, e.clicks AS clicks"
        " FROM events e WHERE e.type='image_done' AND e.t_start IS NOT NULL AND e.t_end IS NOT NULL"
        + proj_filter, params
    ).fetchall()
    if args.max_secs:
        per_image = [r for r in per_image if (r["secs"] or 0) <= args.max_secs]

    by_mode = {"manual": {"secs": [], "clicks": []},
               "assisted": {"secs": [], "clicks": []}}
    for r in per_image:
        if r["mode"] in by_mode and r["secs"] is not None:
            by_mode[r["mode"]]["secs"].append(r["secs"])
            by_mode[r["mode"]]["clicks"].append(r["clicks"] or 0)

    print("# Markr effort report\n")
    print(f"Images timed: manual={len(by_mode['manual']['secs'])}, "
          f"assisted={len(by_mode['assisted']['secs'])}\n")
    print("| metric | manual (med [IQR]) | assisted (med [IQR]) | speed-up |")
    print("|---|---|---|---|")
    for metric in ("secs", "clicks"):
        m = median_iqr(by_mode["manual"][metric])
        a = median_iqr(by_mode["assisted"][metric])
        ratio = (m[0] / a[0]) if a[0] else float("nan")
        label = "seconds/image" if metric == "secs" else "clicks/image"
        print(f"| {label} | {m[0]:.1f} [{m[1]:.1f}-{m[2]:.1f}] | "
              f"{a[0]:.1f} [{a[1]:.1f}-{a[2]:.1f}] | {ratio:.2f}x |")

    # proposal review behaviour (scoped to the same project if given)
    counts = {t: conn.execute(
        "SELECT COUNT(*) FROM events e WHERE e.type=?" + proj_filter, [t] + params
    ).fetchone()[0]
        for t in ("preannotate", "accept", "reject", "ai_mask", "create", "edit", "delete")}
    props = counts["accept"] + counts["reject"]
    print("\n## Proposal review")
    print(f"- detector proposals reviewed: {props} "
          f"(accepted {counts['accept']}, rejected {counts['reject']})")
    if props:
        print(f"- accept rate: {counts['accept']/props*100:.0f}%")
    print(f"- AI click-to-mask annotations: {counts['ai_mask']}")
    print(f"- purely manual creates: {counts['create']}")

    # Count-based effort. Creations are split BY MODE: study mode assigns each
    # image a single condition, so manual-mode creations are the hand-drawn
    # baseline and assisted-mode creations are AI misses the human drew by hand.
    def creates_in(mode):
        return conn.execute(
            "SELECT COUNT(*) FROM events e WHERE e.type='create' AND e.mode=?"
            + proj_filter, [mode] + params).fetchone()[0]
    manual_creates = creates_in("manual")      # boxes drawn by hand in manual-mode images
    assisted_creates = creates_in("assisted")  # AI misses drawn by hand in assisted-mode images
    ai_boxes = counts["accept"]                # AI proposals accepted (assisted mode): ~1 click each
    assisted_final = ai_boxes + assisted_creates
    print("\n## Effort saved (count-based, split by mode)")
    print(f"- manual-mode condition: {manual_creates} boxes, all drawn by hand")
    print(f"- assisted-mode condition: {assisted_final} boxes "
          f"({ai_boxes} accepted from AI + {assisted_creates} AI misses drawn by hand, "
          f"{counts['reject']} proposals rejected)")
    if assisted_final:
        print(f"- AI share of the assisted condition: {ai_boxes/assisted_final*100:.0f}%")
    # Per-box interaction cost (illustrative): a manual box is a two-corner drag
    # (~2 clicks); an accepted proposal is ~1 click. This is a between-image pilot
    # comparison, not a within-image paired measurement — read it as indicative.
    man_per_box = 2.0
    asw_per_box = ((ai_boxes * 1 + counts["reject"] * 1 + assisted_creates * 2) / assisted_final
                   if assisted_final else float("nan"))
    print(f"- per-box interactions (illustrative): manual ~{man_per_box:.1f} vs "
          f"assisted ~{asw_per_box:.2f}")
    print("- NOTE: pilot, single annotator, each image in one assigned mode "
          "(between-image, not paired). Not a validated general speed-up.")

    # optional significance test (unpaired; note the caveat)
    try:
        from scipy.stats import mannwhitneyu
        if by_mode["manual"]["secs"] and by_mode["assisted"]["secs"]:
            u, p = mannwhitneyu(by_mode["manual"]["secs"],
                                by_mode["assisted"]["secs"], alternative="greater")
            print(f"\nMann-Whitney U (manual>assisted seconds): U={u:.0f}, p={p:.4f}")
            print("(For a within-subject design use a paired Wilcoxon on matched images.)")
    except ImportError:
        print("\n(Install scipy for a significance test.)")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "mode", "seconds", "clicks"])
            for r in per_image:
                w.writerow([r["image_id"], r["mode"], r["secs"], r["clicks"]])
        print(f"\nwrote {args.csv}")
    conn.close()


if __name__ == "__main__":
    main()
