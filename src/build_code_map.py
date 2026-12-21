"""
build_code_map.py - parse src/*.py with Python's ast module and write
public/data/code_map.json so dashboard hover tooltips never hard-code
file names or line numbers.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

from src import config
from src.explain import GLOSSARY


def _format_arg(arg: ast.arg, default: ast.expr | None = None) -> str:
    txt = arg.arg
    if default is not None:
        try:
            txt += f"={ast.unparse(default)}"
        except Exception:
            pass
    return txt


def _build_signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str:
    if isinstance(node, ast.ClassDef):
        bases = []
        for b in node.bases:
            try:
                bases.append(ast.unparse(b))
            except Exception:
                bases.append("...")
        return f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"

    args = node.args
    parts: list[str] = []
    pos_args = list(args.posonlyargs) + list(args.args)
    n_defaults = len(args.defaults)
    defaults_aligned = [None] * (len(pos_args) - n_defaults) + list(args.defaults)
    for a, d in zip(pos_args, defaults_aligned):
        parts.append(_format_arg(a, d))
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(_format_arg(a, d))
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    return f"{node.name}({', '.join(parts)})"


def parse_source_file(py_path: Path, root: Path = config.ROOT) -> dict[str, dict]:
    """Parse all top-level functions and classes (plus methods) in one Python file."""
    source = py_path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source, filename=str(py_path))
    rel = py_path.relative_to(root).as_posix()
    symbols: dict[str, dict] = {}

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = int(node.lineno)
            end = int(getattr(node, "end_lineno", start))
            snippet_lines = lines[start - 1 : min(end, start + 14)]
            entry = {
                "file": rel,
                "abs_path": py_path.resolve().as_posix(),
                "name": node.name,
                "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                "start_line": start,
                "end_line": end,
                "signature": _build_signature(node),
                "docstring": (ast.get_docstring(node) or "").strip(),
                "snippet": "\n".join(snippet_lines),
            }
            symbols[f"{rel}:{node.name}"] = entry

            # Also index class methods as file:ClassName.method_name
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        ms = int(sub.lineno)
                        me = int(getattr(sub, "end_lineno", ms))
                        msnip = lines[ms - 1 : min(me, ms + 14)]
                        symbols[f"{rel}:{node.name}.{sub.name}"] = {
                            "file": rel,
                            "abs_path": py_path.resolve().as_posix(),
                            "name": f"{node.name}.{sub.name}",
                            "kind": "method",
                            "start_line": ms,
                            "end_line": me,
                            "signature": _build_signature(sub),
                            "docstring": (ast.get_docstring(sub) or "").strip(),
                            "snippet": "\n".join(msnip),
                        }
    return symbols


def build_code_map(
    src_dir: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    """Scan src/*.py, merge AST metadata with explain.GLOSSARY, and save code_map.json."""
    src_root = src_dir if src_dir is not None else (config.ROOT / "src")
    dest = out_path if out_path is not None else (config.PUBLIC_DATA_DIR / "code_map.json")

    symbols: dict[str, dict] = {}
    for py_file in sorted(src_root.glob("*.py")):
        symbols.update(parse_source_file(py_file, root=src_root.parent))

    glossary_resolved: dict[str, dict] = {}
    missing_refs: list[str] = []
    for key, entry in GLOSSARY.items():
        ref = entry.get("ref", "")
        sym = symbols.get(ref)
        if sym is None:
            missing_refs.append(f"{key} -> {ref}")
            continue
        glossary_resolved[key] = {
            "id": key,
            "title": entry["title"],
            "description": entry["description"],
            "why": entry["why"],
            "formula": entry.get("formula", ""),
            "symbols": entry.get("symbols", {}),
            "limitation": entry.get("limitation", ""),
            "ref": ref,
            "source": sym,
        }

    if missing_refs:
        raise KeyError(f"Unresolved GLOSSARY refs: {missing_refs}")

    payload = {
        "symbols": symbols,
        "glossary": glossary_resolved,
        "counts": {
            "files": len(list(src_root.glob("*.py"))),
            "symbols": len(symbols),
            "glossary_entries": len(glossary_resolved),
        },
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = build_code_map()
    c = payload["counts"]
    print(
        f"Wrote {config.PUBLIC_DATA_DIR / 'code_map.json'}: "
        f"{c['files']} files, {c['symbols']} symbols, {c['glossary_entries']} glossary entries."
    )


if __name__ == "__main__":
    main()
