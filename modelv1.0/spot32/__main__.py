from pathlib import Path
from .pipeline import run

if __name__ == "__main__":
    ws = Path(__file__).resolve().parents[3]
    out = Path(__file__).resolve().parents[2]
    run(ws, out)
