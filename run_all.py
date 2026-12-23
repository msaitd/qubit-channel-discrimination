"""Run the qubit-channel study locally or verify an existing run without rewriting it."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-existing", action="store_true",
                        help="only verify the files already in results/")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Validation needs assertions. Run without -O or PYTHONOPTIMIZE.")
    root = Path(__file__).resolve().parent
    output = root / "results"
    checks = ["verify_tables.py", "verify.py", "refit_all.py"]
    if args.check_existing:
        if not (output / "replicates.csv").is_file() or not list(output.glob("design_*.npz")):
            parser.error("Place the NPZ files from S1 and all CSV and JSON files from S2 in results/ first.")
        steps = checks
    else:
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error("Existing results/ found. Use --check-existing or start in a clean copy.")
        steps = ["experiment.py", "analyse.py", "envelopes.py", *checks, "plot.py"]
    for script in steps:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-B", str(root / script)], cwd=root, check=True)
    print("Verified:", output)


if __name__ == "__main__":
    main()
