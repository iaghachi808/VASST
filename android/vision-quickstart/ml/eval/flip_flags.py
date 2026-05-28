#!/usr/bin/env python3
"""
Switch the VASST relevance-filter ablation flags between evaluation conditions.

The flags live as `const val` declarations in
  app/src/main/java/.../objectdetector2/RelevanceFilter.kt

This script rewrites those declarations to match a named condition (C0–C6 as
defined in EVAL_PROTOCOL.md), so the evaluation loop is one command per build:

    python ml/eval/flip_flags.py C1
    ./gradlew clean :app:installDebug

`clean` is required because `const val` is compile-time constant in Kotlin —
incremental compilation can otherwise inline the previous value at call sites.

Usage:
    python flip_flags.py <condition>     # set flags for C0..C6
    python flip_flags.py --status        # show current values

Run from anywhere — the script resolves paths relative to its own location.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path
from typing import NamedTuple

# Windows cp1252 stdout chokes on Unicode glyphs; reconfigure to UTF-8 if possible.
if isinstance(sys.stdout, io.TextIOWrapper):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass


# Condition table — keep in sync with EVAL_PROTOCOL.md and analyze_log.py.
class FlagSet(NamedTuple):
    confidence: bool
    spatial: bool
    semantic: bool
    redundancy: bool
    custom: bool


CONDITIONS: dict[str, FlagSet] = {
    "C0": FlagSet(True,  False, False, False, False),  # naive baseline
    "C1": FlagSet(True,  True,  True,  True,  True ),  # full VASST
    "C2": FlagSet(False, True,  True,  True,  True ),  # minus confidence
    "C3": FlagSet(True,  False, True,  True,  True ),  # minus spatial
    "C4": FlagSet(True,  True,  False, True,  True ),  # minus semantic
    "C5": FlagSet(True,  True,  True,  False, True ),  # minus redundancy
    "C6": FlagSet(True,  True,  True,  True,  False),  # no custom classifier
}

# Maps a Kotlin flag name to which slot of FlagSet it occupies.
FLAG_LINE_NAMES = {
    "ENABLE_CONFIDENCE_THRESHOLD":   "confidence",
    "ENABLE_SPATIAL_WEIGHTING":      "spatial",
    "ENABLE_SEMANTIC_PRIORITY":      "semantic",
    "ENABLE_REDUNDANCY_SUPPRESSION": "redundancy",
    "ENABLE_CUSTOM_CLASSIFIER":      "custom",
}

# Pattern matches "        const val ENABLE_FOO = true" with any whitespace.
FLAG_LINE = re.compile(
    r"^(\s*const\s+val\s+(ENABLE_\w+)\s*=\s*)(true|false)(\b.*)$"
)

REPO_ROOT = Path(__file__).resolve().parents[2]   # .../vision-quickstart
RELEVANCE_FILTER = (
    REPO_ROOT / "app" / "src" / "main" / "java" / "com" / "google" / "mlkit"
    / "vision" / "demo" / "kotlin" / "objectdetector2" / "RelevanceFilter.kt"
)


def read_current_flags() -> dict[str, bool]:
    found: dict[str, bool] = {}
    for line in RELEVANCE_FILTER.read_text(encoding="utf-8").splitlines():
        m = FLAG_LINE.match(line)
        if m and m.group(2) in FLAG_LINE_NAMES:
            found[m.group(2)] = (m.group(3) == "true")
    return found


def write_flags(target: FlagSet) -> tuple[int, list[str]]:
    """Rewrite the file in place, return (n_changed, list-of-change-descriptions)."""
    out_lines: list[str] = []
    changes: list[str] = []
    src = RELEVANCE_FILTER.read_text(encoding="utf-8").splitlines(keepends=False)
    for line in src:
        m = FLAG_LINE.match(line)
        if m and m.group(2) in FLAG_LINE_NAMES:
            flag_name = m.group(2)
            slot = FLAG_LINE_NAMES[flag_name]
            desired = bool(getattr(target, slot))
            current = (m.group(3) == "true")
            if current != desired:
                new_line = f"{m.group(1)}{'true' if desired else 'false'}{m.group(4)}"
                changes.append(
                    f"  {flag_name}: {str(current).lower()} -> {str(desired).lower()}"
                )
                out_lines.append(new_line)
                continue
        out_lines.append(line)
    if changes:
        RELEVANCE_FILTER.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return len(changes), changes


def print_status() -> None:
    if not RELEVANCE_FILTER.exists():
        sys.exit(f"RelevanceFilter.kt not found at {RELEVANCE_FILTER}")
    current = read_current_flags()
    fs = FlagSet(
        confidence=current.get("ENABLE_CONFIDENCE_THRESHOLD", False),
        spatial=current.get("ENABLE_SPATIAL_WEIGHTING", False),
        semantic=current.get("ENABLE_SEMANTIC_PRIORITY", False),
        redundancy=current.get("ENABLE_REDUNDANCY_SUPPRESSION", False),
        custom=current.get("ENABLE_CUSTOM_CLASSIFIER", False),
    )
    matched = next((cid for cid, cfg in CONDITIONS.items() if cfg == fs), None)
    print(f"Current flags ({RELEVANCE_FILTER.relative_to(REPO_ROOT)}):")
    for k, v in current.items():
        print(f"  {k:<32} = {v}")
    print(f"\nMatches: {matched or '(custom config, not in C0–C6)'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "condition", nargs="?",
        help="Condition ID (C0, C1, C2, C3, C4, C5, C6)."
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Show the current flag values and which condition they correspond to."
    )
    args = parser.parse_args()

    if not RELEVANCE_FILTER.exists():
        sys.exit(f"RelevanceFilter.kt not found at {RELEVANCE_FILTER}")

    if args.status or not args.condition:
        print_status()
        if not args.status:
            print("\nNo condition supplied. Pass one of:", ", ".join(CONDITIONS))
        return

    cid = args.condition.upper()
    if cid not in CONDITIONS:
        sys.exit(f"Unknown condition {cid!r}. Choose from {sorted(CONDITIONS)}.")

    target = CONDITIONS[cid]
    n_changed, changes = write_flags(target)
    print(f"Set RelevanceFilter.kt to {cid}.")
    print(f"  confidence={target.confidence}, spatial={target.spatial}, "
          f"semantic={target.semantic}, redundancy={target.redundancy}, "
          f"custom_classifier={target.custom}")
    if n_changed == 0:
        print("  (no flag changes — file was already in this state)")
    else:
        print(f"  {n_changed} flag(s) changed:")
        for c in changes:
            print(c)
        print()
        print("Now rebuild + install:")
        print("    ./gradlew clean :app:installDebug")


if __name__ == "__main__":
    main()
