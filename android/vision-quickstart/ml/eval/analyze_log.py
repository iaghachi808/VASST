#!/usr/bin/env python3
"""
VASST decision-log analyser.

Consumes one or more vasst_decisions.jsonl files (each may contain multiple
sessions — every `_session_start` line opens a new session), computes per-session
summary statistics, and prints a Markdown comparison table that drops cleanly
into a thesis chapter.

The schema written by RelevanceFilter.DecisionLogger:

  Session header line (one per app launch):
    {"_session_start": "<iso>", "confidence": bool, "spatial": bool,
     "semantic": bool, "redundancy": bool, "custom_classifier": bool}

  Frame line (one per processed frame after the frameInterval throttle):
    {
      "t":          int  millis-since-epoch,
      "raw":        int  raw detections from ML Kit this frame,
      "after_conf": int  count after confidence threshold,
      "after_rank": int  count after spatial+semantic ranking,
      "announced":  str  the spoken sentence            (mutually-exclusive
      "suppressed": str  reason it was held back        with "announced"),
      "top": [
        {"label": str, "src": "custom"|"mlkit", "prox": str,
         "prio": int,  "conf": float}, ...
      ]
    }

Usage:
  python analyze_log.py <log.jsonl> [<log2.jsonl> ...] [--csv] [--chart out.png]

The analyser auto-recognises the seven ablation conditions defined in
EVAL_PROTOCOL.md by matching the flag tuple in the session header.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Windows consoles default to cp1252 which can't encode common Unicode glyphs
# (em-dashes, arrows). Reconfigure to UTF-8 so any pretty-printing works
# regardless of platform. Harmless on macOS/Linux where stdout is already UTF-8.
if isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass


# ---------------------------------------------------------------------------
# Condition recognition
# ---------------------------------------------------------------------------
# Mapping from a (confidence, spatial, semantic, redundancy, custom) flag tuple
# to a condition ID. Anything outside this map is labelled "Custom config".
CONDITIONS: dict[tuple[bool, bool, bool, bool, bool], str] = {
    # (conf, spatial, semantic, redundancy, custom_classifier)
    (True,  False, False, False, False): "C0 (naive baseline)",
    (True,  True,  True,  True,  True ): "C1 (full VASST)",
    (False, True,  True,  True,  True ): "C2 (minus confidence)",
    (True,  False, True,  True,  True ): "C3 (minus spatial)",
    (True,  True,  False, True,  True ): "C4 (minus semantic)",
    (True,  True,  True,  False, True ): "C5 (minus redundancy)",
    (True,  True,  True,  True,  False): "C6 (no custom classifier)",
}


def condition_label(flags: dict) -> str:
    # Sessions recorded before the custom_classifier-stamp patch don't have that
    # key — defaulting it to False would mis-classify them as C6. Bail out with a
    # legacy label so the user knows the row is pre-instrumentation history, not a
    # genuine condition.
    if "custom_classifier" not in flags:
        return "Legacy session (pre-instrumentation, ignore)"
    key = (
        bool(flags.get("confidence", False)),
        bool(flags.get("spatial", False)),
        bool(flags.get("semantic", False)),
        bool(flags.get("redundancy", False)),
        bool(flags.get("custom_classifier", False)),
    )
    return CONDITIONS.get(key, f"Custom config {key}")


# ---------------------------------------------------------------------------
# Session model
# ---------------------------------------------------------------------------

@dataclass
class Session:
    """One contiguous stretch of frames between two session_start markers."""
    started_at: str
    flags: dict
    frames: list[dict] = field(default_factory=list)

    @property
    def label(self) -> str:
        return condition_label(self.flags)

    def duration_seconds(self) -> float:
        ts = [f["t"] for f in self.frames if "t" in f]
        if len(ts) < 2:
            return 0.0
        return (max(ts) - min(ts)) / 1000.0

    def n_announces(self) -> int:
        return sum(1 for f in self.frames if "announced" in f)

    def n_suppressed(self) -> int:
        return sum(1 for f in self.frames if "suppressed" in f)

    def n_total_decisions(self) -> int:
        # Every frame line is either an announce or a suppress.
        return self.n_announces() + self.n_suppressed()

    def announces_per_minute(self) -> float:
        d = self.duration_seconds()
        return (self.n_announces() / d * 60.0) if d > 0 else 0.0

    def suppression_rate(self) -> float:
        total = self.n_total_decisions()
        return (self.n_suppressed() / total) if total > 0 else 0.0

    def suppression_breakdown(self) -> dict[str, int]:
        c: collections.Counter[str] = collections.Counter()
        for f in self.frames:
            if "suppressed" in f:
                c[f["suppressed"]] += 1
        return dict(c)

    def source_attribution(self) -> dict[str, int]:
        """Across announced frames, count how often each label source fired."""
        c: collections.Counter[str] = collections.Counter()
        for f in self.frames:
            if "announced" not in f:
                continue
            for det in f.get("top", []):
                src = det.get("src", "unknown")
                c[src] += 1
        return dict(c)

    def top_labels(self, k: int = 5) -> list[tuple[str, int]]:
        c: collections.Counter[str] = collections.Counter()
        for f in self.frames:
            if "announced" not in f:
                continue
            for det in f.get("top", []):
                c[det.get("label", "?")] += 1
        return c.most_common(k)

    def avg_raw(self) -> float:
        vals = [f.get("raw", 0) for f in self.frames]
        return (sum(vals) / len(vals)) if vals else 0.0

    def funnel(self) -> tuple[int, int, int, int]:
        """Total (raw, after_confidence, after_rank, announces) — pipeline drop counts."""
        raw = sum(f.get("raw", 0) for f in self.frames)
        ac = sum(f.get("after_conf", 0) for f in self.frames)
        ar = sum(f.get("after_rank", 0) for f in self.frames)
        ann = self.n_announces()
        return raw, ac, ar, ann


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_logs(paths: Iterable[Path]) -> list[Session]:
    sessions: list[Session] = []
    current: Session | None = None
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"  [warn]{path}:{line_no} skipped malformed JSON: {e}",
                          file=sys.stderr)
                    continue
                if "_session_start" in obj:
                    if current is not None:
                        sessions.append(current)
                    current = Session(
                        started_at=obj["_session_start"],
                        flags={k: v for k, v in obj.items() if k != "_session_start"},
                    )
                else:
                    if current is None:
                        # Frame line before any session header — synthesise one.
                        current = Session(started_at="unknown", flags={})
                    current.frames.append(obj)
    if current is not None:
        sessions.append(current)
    return sessions


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _fmt_pct(numer: int, denom: int) -> str:
    if denom == 0:
        return "—"
    return f"{numer * 100.0 / denom:.1f}%"


def print_session_detail(s: Session) -> None:
    print(f"## {s.label}")
    print(f"_started {s.started_at}, flags {s.flags}_")
    print()
    print(f"- Duration: **{s.duration_seconds():.1f} s** ({s.duration_seconds()/60:.1f} min)")
    print(f"- Frames decided: **{s.n_total_decisions()}**")
    print(f"- Announcements: **{s.n_announces()}** "
          f"({s.announces_per_minute():.2f} per minute)")
    print(f"- Suppression rate: **{s.suppression_rate()*100:.1f}%**")
    print(f"- Avg raw detections / frame: **{s.avg_raw():.2f}**")
    raw, ac, ar, ann = s.funnel()
    print(f"- Pipeline funnel: raw {raw} -> after-conf {ac} -> after-rank {ar} -> announced {ann}")

    sup = s.suppression_breakdown()
    if sup:
        print("\n**Suppression reasons**")
        for reason, count in sorted(sup.items(), key=lambda kv: -kv[1]):
            print(f"  - `{reason}`: {count} ({_fmt_pct(count, sum(sup.values()))})")

    src = s.source_attribution()
    if src:
        total_src = sum(src.values())
        print("\n**Label source on announced detections**")
        for k in ("custom", "mlkit", "unknown"):
            if k in src:
                print(f"  - {k}: {src[k]} ({_fmt_pct(src[k], total_src)})")

    top = s.top_labels()
    if top:
        print("\n**Top-5 announced labels**")
        for label, count in top:
            print(f"  - {label}: {count}")
    print()


def print_comparison_table(sessions: list[Session], as_csv: bool = False) -> None:
    """Side-by-side comparison ready to paste into Chapter 5."""
    headers = [
        "Condition", "Duration (s)", "Anns", "Anns/min",
        "Suppress %", "Custom %", "ML Kit %", "Avg raw/frame",
    ]
    rows: list[list[str]] = []
    for s in sessions:
        src = s.source_attribution()
        total_src = sum(src.values()) or 1
        rows.append([
            s.label,
            f"{s.duration_seconds():.1f}",
            str(s.n_announces()),
            f"{s.announces_per_minute():.2f}",
            f"{s.suppression_rate()*100:.1f}",
            f"{src.get('custom', 0) * 100.0 / total_src:.1f}" if src else "—",
            f"{src.get('mlkit',  0) * 100.0 / total_src:.1f}" if src else "—",
            f"{s.avg_raw():.2f}",
        ])

    if as_csv:
        import csv
        w = csv.writer(sys.stdout)
        w.writerow(headers)
        w.writerows(rows)
        return

    # Markdown table.
    widths = [max(len(headers[i]), max((len(r[i]) for r in rows), default=0))
              for i in range(len(headers))]
    def fmt_row(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    print(fmt_row(headers))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        print(fmt_row(r))


def render_chart(sessions: list[Session], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [warn]matplotlib not installed; skipping chart", file=sys.stderr)
        return
    labels = [s.label.split(" ")[0] for s in sessions]  # "C0", "C1", ...
    rates = [s.announces_per_minute() for s in sessions]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, rates, color="#2ECC71")
    ax.set_ylabel("Announcements per minute")
    ax.set_title("VASST relevance filter ablation — announcement rate by condition")
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{rate:.1f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote chart ->{out_path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    p.add_argument("logs", nargs="+", type=Path,
                   help="One or more vasst_decisions.jsonl files.")
    p.add_argument("--no-detail", action="store_true",
                   help="Skip the per-session detail block (just the comparison table).")
    p.add_argument("--csv", action="store_true",
                   help="Emit the comparison table as CSV instead of Markdown.")
    p.add_argument("--chart", type=Path, default=None,
                   help="Write a matplotlib bar chart of announcement rates to this path.")
    p.add_argument("--best-per-condition", action="store_true",
                   help="Collapse multiple sessions of the same condition to a single row: "
                        "the longest one. Drops 'Legacy session' rows. "
                        "Use this for the paste-into-Chapter-5 table.")
    p.add_argument("--min-duration", type=float, default=0.0,
                   help="Filter out sessions shorter than this many seconds. "
                        "Useful with --best-per-condition to ignore stub launches.")
    args = p.parse_args()

    sessions = parse_logs(args.logs)
    if not sessions:
        print("No sessions found.", file=sys.stderr)
        sys.exit(1)

    if args.min_duration > 0:
        sessions = [s for s in sessions if s.duration_seconds() >= args.min_duration]

    if args.best_per_condition:
        # For each unique condition label, keep the session with the longest duration.
        # Legacy/pre-instrumentation rows are dropped entirely — they're not a real
        # condition, just historical noise.
        sessions = [s for s in sessions if not s.label.startswith("Legacy")]
        best: dict[str, Session] = {}
        for s in sessions:
            existing = best.get(s.label)
            if existing is None or s.duration_seconds() > existing.duration_seconds():
                best[s.label] = s
        sessions = list(best.values())

    # Sort by condition label for deterministic output (C0, C1, C2, ...).
    sessions.sort(key=lambda s: s.label)

    if not args.no_detail and not args.csv:
        print(f"# VASST evaluation — {len(sessions)} session(s)\n")
        for s in sessions:
            print_session_detail(s)
        print("\n## Comparison table\n")
    print_comparison_table(sessions, as_csv=args.csv)

    if args.chart:
        render_chart(sessions, args.chart)


if __name__ == "__main__":
    main()
