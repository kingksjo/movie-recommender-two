"""CLI entrypoint: `python -m src.sid` runs Option 2 across all 4 encoders."""

from pathlib import Path

from .pipeline import run_all_encoders

if __name__ == "__main__":
    run_all_encoders(root=Path(__file__).resolve().parents[2])
