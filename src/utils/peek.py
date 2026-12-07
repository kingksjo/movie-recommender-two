"""Token-efficient CLI reader for `.ipynb` and `.csv` files.

Avoids dumping base64 PNGs, verbose Jupyter JSON metadata, or thousands of raw CSV
rows into an LLM context window (~95-99% token reduction).

Usage:
    python -m src.utils.peek path/to/file.ipynb [--code] [--max-lines 25]
    python -m src.utils.peek path/to/file.csv   [--rows 10]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def peek_csv(path: Path, rows: int = 10) -> None:
    df = pd.read_csv(path)
    print(f"CSV: {path} | shape={df.shape[0]:,} rows x {df.shape[1]} cols")
    if len(df) <= 15 and df.shape[1] > 6:
        print(df.T.to_string())
        return
    if len(df) <= rows:
        print(df.to_string(index=False))
        return
    print(f"Columns: {list(df.columns)}")
    print(f"\n--- Head ({rows}) ---")
    print(df.head(rows).to_string(index=False))
    num = df.select_dtypes(include="number")
    if not num.empty:
        print("\n--- Numeric Summary ---")
        print(num.describe().round(4).to_string())


def peek_ipynb(path: Path, show_code: bool = False, max_lines: int = 25) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    n_code = sum(1 for c in cells if c.get("cell_type") == "code")
    n_md = sum(1 for c in cells if c.get("cell_type") == "markdown")
    print(f"IPYNB: {path} | {len(cells)} cells ({n_code} code, {n_md} markdown)")

    for i, c in enumerate(cells):
        ctype = c.get("cell_type", "")
        src_lines = "".join(c.get("source", [])).splitlines()
        first = src_lines[0] if src_lines else "(empty)"
        if ctype == "markdown":
            print(f"\n[Cell {i} MD] {first[:100]}")
            continue
        if ctype != "code":
            continue

        exec_cnt = c.get("execution_count")
        print(f"\n[Cell {i} CODE #{exec_cnt}] {first[:100]}")
        if show_code:
            for ln in src_lines[:max_lines]:
                print(f"  | {ln}")
            if len(src_lines) > max_lines:
                print(f"  | ... (+{len(src_lines) - max_lines} code lines omitted)")

        for out in c.get("outputs", []):
            otype = out.get("output_type")
            if otype == "stream":
                lines = "".join(out.get("text", [])).splitlines()
                # Collapse repetitive mid-epoch step logs when output is long
                if len(lines) > max_lines:
                    filtered = [l for l in lines if not l.lstrip().startswith("[Ep ")]
                    if len(filtered) <= max_lines:
                        lines = filtered
                    else:
                        head = lines[: max_lines // 2]
                        tail = lines[-(max_lines // 2) :]
                        lines = head + [f"... ({len(lines) - len(head) - len(tail)} lines omitted) ..."] + tail
                for ln in lines:
                    print(f"  {ln}")
            elif otype in ("execute_result", "display_data"):
                data = out.get("data", {})
                if "image/png" in data:
                    b64_len = len(data["image/png"]) if isinstance(data["image/png"], str) else sum(len(x) for x in data["image/png"])
                    print(f"  [image/png omitted: {b64_len:,} base64 chars]")
                elif "text/plain" in data:
                    txt = "".join(data["text/plain"]).splitlines()
                    for ln in txt[:max_lines]:
                        print(f"  {ln}")
                    if len(txt) > max_lines:
                        print(f"  ... (+{len(txt) - max_lines} lines omitted)")
            elif otype == "error":
                print(f"  ERROR: {out.get('ename')}: {out.get('evalue')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Token-efficient viewer for .ipynb and .csv files.")
    parser.add_argument("path", type=Path, help="Path to .ipynb or .csv file")
    parser.add_argument("--code", action="store_true", help="Include code lines for .ipynb")
    parser.add_argument("--rows", type=int, default=10, help="Max rows for .csv preview")
    parser.add_argument("--max-lines", type=int, default=25, help="Max output lines per cell")
    args = parser.parse_args()

    suf = args.path.suffix.lower()
    if suf == ".csv":
        peek_csv(args.path, rows=args.rows)
    elif suf == ".ipynb":
        peek_ipynb(args.path, show_code=args.code, max_lines=args.max_lines)
    else:
        raise ValueError(f"Unsupported file type: {suf} (expected .csv or .ipynb)")


if __name__ == "__main__":
    main()
