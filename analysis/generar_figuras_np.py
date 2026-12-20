"""Generate the article and preprint plots from the bundled supplementary software."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from duration_evidence import SOFTWARE, SOFTWARE_SHA


def generate(out):
    """Keep the original command line and use the same plot code as the paper."""
    if hashlib.sha256(SOFTWARE.read_bytes()).hexdigest() != SOFTWARE_SHA:
        raise ValueError(f"Unexpected supplementary software digest for {SOFTWARE.name}")
    with tempfile.TemporaryDirectory() as work:
        with zipfile.ZipFile(SOFTWARE) as archive:
            archive.extractall(work)
        subprocess.run([sys.executable, "-B", "make_figures.py", "--output",
                        str(Path(out).resolve())], cwd=work, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SOFTWARE.parent / "figures")
    generate(parser.parse_args().output)
