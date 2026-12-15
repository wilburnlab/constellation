"""Import boundary of the annotation engine.

``constellation.annotation`` is a top-level peer of the domain modules that
imports ``core``, ``thirdparty`` and ``catalog`` and nothing else (the root
``CLAUDE.md``'s DAG): it is keyed by protein sequence and knows nothing of
an atlas, a cluster or a mass-spec library. Projecting its results onto an
atlas is ``sequencing.transcriptome.annotate``'s, which imports the engine,
never the reverse.

Checked twice: statically, every import in its source (at any depth, so a
lazy import inside a function counts); and at runtime, importing every
module of it loads no domain module.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import constellation.annotation

ROOT = Path(constellation.annotation.__file__).resolve().parent
ALLOWED = {"annotation", "core", "thirdparty", "catalog", "_version"}
DOMAINS = (
    "massspec",
    "sequencing",
    "structure",
    "codon",
    "nmr",
    "chromatography",
    "electrophoresis",
    "models",
    "viz",
    "cli",
    "transcriptome_to_proteome",
)


def _modules() -> list[str]:
    return sorted(
        "constellation.annotation"
        + (
            ""
            if p.stem == "__init__"
            else "." + ".".join(p.relative_to(ROOT).with_suffix("").parts)
        )
        for p in ROOT.rglob("*.py")
    )


def _imports(path: Path) -> list[tuple[int, str]]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append((node.lineno, node.module))
        elif isinstance(node, ast.ImportFrom) and node.level:
            out.append((node.lineno, "<relative>"))
    return out


def test_annotation_imports_only_core_thirdparty_catalog():
    bad = []
    for path in sorted(ROOT.rglob("*.py")):
        for line, name in _imports(path):
            if name == "<relative>":
                bad.append(f"{path.name}:{line} relative import (spell it out)")
            elif name == "constellation" or name.startswith("constellation."):
                part = name.split(".")[1] if "." in name else ""
                if part not in ALLOWED:
                    bad.append(f"{path.relative_to(ROOT)}:{line} imports {name}")
    assert not bad, "\n".join(bad)


def test_importing_the_engine_loads_no_domain_module():
    code = (
        "import importlib, sys\n"
        f"for m in {_modules()!r}: importlib.import_module(m)\n"
        "print(sorted({m.split('.')[1] for m in sys.modules if m.startswith('constellation.')}))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    loaded = set(eval(out))
    assert not loaded & set(DOMAINS), f"loaded {sorted(loaded & set(DOMAINS))}"


def test_no_domain_module_is_imported_by_the_engine_lazily_by_string():
    # import_module("constellation.<domain>...") would dodge the AST check.
    for path in sorted(ROOT.rglob("*.py")):
        text = path.read_text()
        for domain in DOMAINS:
            assert (
                f'"constellation.{domain}' not in text
                and f"'constellation.{domain}" not in text
            ), f"{path.name} names constellation.{domain}"
