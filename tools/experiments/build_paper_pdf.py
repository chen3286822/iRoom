"""Compile a versioned manuscript in `docs/paper/` (default: latest `main_v*.tex`, fallback `main.tex`) to PDF locally using cached Tectonic (or system pdflatex).

Usage:
    python -m tools.experiments.build_paper_pdf
    python -m tools.experiments.build_paper_pdf --tex main_v2.tex
    python -m tools.experiments.build_paper_pdf --eval-root artifacts/studio/private_runs/paper_v1_mac --open
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "docs/paper"
TECTONIC_BIN = ROOT / "artifacts/studio/cache/tectonic/tectonic"


def _make_placeholder_png(path: Path, title: str, subtitle: str, size=(1200, 520)) -> None:
    im = Image.new("RGB", size, (245, 248, 249))
    draw = ImageDraw.Draw(im)
    w, h = size
    draw.rectangle([8, 8, w - 9, h - 9], outline=(0, 118, 107), width=4)
    draw.text((w // 2, h // 2 - 22), title, fill=(24, 46, 52), anchor="mm")
    draw.text((w // 2, h // 2 + 20), subtitle, fill=(93, 107, 115), anchor="mm")
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def sync_assets(paper_dir: Path, eval_root: Path | None) -> bool:
    """Populate figures and tables from `eval_root` if ready; otherwise emit clean draft placeholders."""
    fig_dir = paper_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_tex = paper_dir / "tables_generated.tex"

    if eval_root is not None and (eval_root / "paper_results.json").is_file() and (eval_root / "tables.tex").is_file():
        subprocess.run(
            [sys.executable, "-m", "tools.experiments.make_paper_figures", str(eval_root), str(fig_dir)],
            check=True,
            cwd=ROOT,
        )
        shutil.copy2(eval_root / "tables.tex", tables_tex)
        return True

    # Draft placeholders so PDF compiles cleanly while benchmarks are running
    placeholders = [
        ("fig_teaser.png", "Figure 1 Placeholder: Teaser (S2 Tea Table & S1 Bookshelf)", "Will be auto-populated when paper_eval_mac.py finishes"),
        ("fig_ablation_roi.png", "Figure 2 Placeholder: 3-Scene x 6-Method ROI Zoom Grid", "Will be auto-populated when paper_eval_mac.py finishes"),
        ("fig_geometry_floaters.png", "Figure 3 Placeholder: Floater & Metric Depth Error Heatmaps", "Will be auto-populated when paper_eval_mac.py finishes"),
    ]
    for fname, title, sub in placeholders:
        p = fig_dir / fname
        if not p.is_file():
            _make_placeholder_png(p, title, sub)

    if not tables_tex.is_file():
        tables_tex.write_text(
            "% Draft placeholder table (replaced automatically once paper_eval_mac.py finishes)\n"
            "\\begin{table*}[t]\n"
            "\\centering\n"
            "\\caption{Quantitative benchmark results on \\texttt{S1\\_bookshelf}, \\texttt{S2\\_tea\\_table}, and \\texttt{S3\\_sideboard} (benchmark currently running).}\n"
            "\\begin{tabular}{lccccc}\n"
            "\\toprule\n"
            "Method & Aligned PSNR (dB) & Vision OCR (\\%) & Edge Width (px) & Floater (\\%) & Size (MiB) \\\\\n"
            "\\midrule\n"
            "Brush 0.3.0 / Ablations / Ours & \\multicolumn{5}{c}{\\emph{Pending completion of ongoing Mac M3 Pro evaluation run}} \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table*}\n",
            encoding="utf8",
        )
    return False


def find_compiler() -> tuple[str, Path]:
    if TECTONIC_BIN.is_file():
        return "tectonic", TECTONIC_BIN
    for name in ("tectonic", "pdflatex", "xelatex"):
        found = shutil.which(name)
        if found:
            return name, Path(found)
    raise FileNotFoundError(
        f"找不到 LaTeX 编译器（已检查 {TECTONIC_BIN} 及 PATH 中的 tectonic/pdflatex）"
    )


def resolve_tex_name(paper_dir: Path, tex_arg: str | None = None) -> str:
    if tex_arg:
        return Path(tex_arg).name
    versioned = sorted(paper_dir.glob("main_v*.tex"), key=lambda p: p.name)
    if versioned:
        return versioned[-1].name
    return "main.tex"


def compile_pdf(paper_dir: Path, tex_name: str = "main.tex") -> Path:
    kind, binary = find_compiler()
    tex_path = paper_dir / tex_name
    stem = tex_path.stem
    if kind == "tectonic":
        subprocess.run([str(binary), str(tex_path)], cwd=paper_dir, check=True)
    else:
        subprocess.run([str(binary), "-interaction=nonstopmode", tex_path.name], cwd=paper_dir, check=True)
        if shutil.which("bibtex"):
            subprocess.run(["bibtex", stem], cwd=paper_dir, check=False)
        subprocess.run([str(binary), "-interaction=nonstopmode", tex_path.name], cwd=paper_dir, check=True)
        subprocess.run([str(binary), "-interaction=nonstopmode", tex_path.name], cwd=paper_dir, check=True)
    pdf_path = paper_dir / f"{stem}.pdf"
    if not pdf_path.is_file():
        raise RuntimeError(f"编译完成但未找到输出文件: {pdf_path}")
    return pdf_path


def make_overleaf_zip(paper_dir: Path, zip_path: Path, tex_name: str = "main.tex") -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (tex_name, "refs.bib", "tables_generated.tex"):
            p = paper_dir / rel
            if p.is_file():
                zf.write(p, rel)
        fig_dir = paper_dir / "figures"
        if fig_dir.is_dir():
            for fp in sorted(fig_dir.glob("*.png")):
                zf.write(fp, f"figures/{fp.name}")
    return zip_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    ap.add_argument("--tex", type=str, default=None, help="TeX filename inside paper-dir (default: latest main_v*.tex)")
    ap.add_argument("--eval-root", type=Path, default=None)
    ap.add_argument("--zip", type=Path, default=None, help="Optional Overleaf upload ZIP output path")
    ap.add_argument("--open", action="store_true", help="Open compiled PDF in macOS Preview")
    args = ap.parse_args()

    tex_name = resolve_tex_name(args.paper_dir, args.tex)
    used_real = sync_assets(args.paper_dir, args.eval_root)
    pdf_path = compile_pdf(args.paper_dir, tex_name=tex_name)
    mode = "FINAL" if used_real else "DRAFT"
    print(f"[{mode}] Compiled PDF ({tex_name}) -> {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KiB)")
    if args.zip:
        zp = make_overleaf_zip(args.paper_dir, args.zip, tex_name=tex_name)
        print(f"Created Overleaf bundle -> {zp}")
    if args.open and sys.platform == "darwin":
        subprocess.run(["open", str(pdf_path)], check=False)


if __name__ == "__main__":
    main()
