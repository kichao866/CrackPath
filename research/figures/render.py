"""Recreate CrackPath figures from their adjacent data, in a separate output folder."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, hashlib, runpy, shutil, sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def render():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "numbers",
        nargs="*",
        type=int,
        help="1 to 12. The default draws the six figures with fully distributed inputs.",
    )
    ap.add_argument("--lang", choices=["en", "zh", "both"], default="en")
    ap.add_argument("--format", default="pdf", help="Comma-separated subset of pdf, svg, png")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--output", type=Path, default=ROOT / "rebuilt")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Compare rebuilt files to the ones used for review. Leave no extra copies.",
    )
    a = ap.parse_args()
    if a.check and (a.lang != "en" or a.format != "png"):
        ap.error("Use --check with --format png --lang en for the archived panels.")
    ids = sorted(set(a.numbers)) or [3, 6, 7, 8, 9, 11]
    if not 1 <= min(ids) <= max(ids) <= 12:
        ap.error("Choose figures 1 to 12.")
    fmts = a.format.split(",")
    if not set(fmts) <= set(["pdf", "svg", "png"]):
        ap.error("Please choose pdf, svg or png.")
    if not a.check:
        a.output.mkdir(parents=True, exist_ok=True)
    original_args = sys.argv[:]
    with TemporaryDirectory(prefix="crackpath_draw_") as tmp:
        dest = Path(tmp)
        for i in ids:
            tag = f"Fig{i:02d}"
            d = ROOT / "Figures" / tag
            q = dest / "Figures" / tag
            numbers = ROOT.parents[1] / "results" / "figures" / tag
            shutil.copytree(numbers, q / "data")
            if (d / "data").exists():
                shutil.copytree(d / "data", q / "data", dirs_exist_ok=True)
            optional = __import__("json").loads(
                (ROOT / "optional_inputs.json").read_text(encoding="utf-8")
            )
            absent = [
                r
                for r in optional
                if r.startswith("Figures/" + tag + "/") and not (ROOT / r).is_file()
            ]
            if absent:
                raise SystemExit(
                    f"{tag} requires local inputs. See optional_inputs.json. Missing: "
                    + ", ".join(absent)
                )
            shutil.copy2(d / "draw.py", q / "draw.py")
            try:
                sys.argv = [
                    str(q / "draw.py"),
                    "--format",
                    a.format,
                    "--dpi",
                    str(a.dpi),
                    "--lang",
                    a.lang,
                ]
                runpy.run_path(str(q / "draw.py"), run_name="__main__")
            finally:
                sys.argv = original_args
            for lang in (["", "_ZH"] if a.lang == "both" else ["_ZH" if a.lang == "zh" else ""]):
                for ext in fmts:
                    name = tag + lang + "." + ext
                    if a.check:
                        same = (
                            hashlib.sha256((q / name).read_bytes()).digest()
                            == hashlib.sha256(
                                (ROOT.parents[1] / "assets" / name).read_bytes()
                            ).digest()
                        )
                        print(
                            name,
                            (
                                "matches"
                                if same
                                else "differs (check package versions, platform and fonts)"
                            ),
                            flush=True,
                        )
                        if not same:
                            raise ValueError("Rendering mismatch for " + name)
                    else:
                        destfile = (a.output / name).resolve()
                        if (ROOT / "Figures") in destfile.parents:
                            raise ValueError(
                                "Choose an output folder outside the original Figures folder."
                            )
                        shutil.copyfile(q / name, destfile)
                        print(destfile, flush=True)


if __name__ == "__main__":
    render()
