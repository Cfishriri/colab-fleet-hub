"""Local CLI entry point; prefer the real package over this same-named script."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from colab_hub.cli import main
    raise SystemExit(main())
