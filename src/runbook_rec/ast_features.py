"""AST-based extraction of script-node semantics — proper parsing, no regex.

Extracts from embedded Python source:
- signature params with defaults and annotations
- file extensions actually read/written (open(), pandas readers, Path ops)
- direction-aware file evidence: reads vs writes
- third-party imports (domain signal)

The file-extension evidence is the key upgrade: scripts that write .fasta
produce fasta files; scripts that read .csv consume tables. This can
strengthen port dtype inference where the registry only knows 'any'.
"""
from __future__ import annotations

import ast
from typing import Any

EXT_DTYPE = {
    "csv": "table", "tsv": "table", "parquet": "table", "xlsx": "table",
    "fasta": "fasta", "fa": "fasta", "fastq": "fastq", "fq": "fastq",
    "bam": "bam", "sam": "sam", "vcf": "vcf", "bed": "bed", "gff": "gff", "gtf": "gtf",
    "pdb": "structure", "sdf": "molecule", "mol2": "molecule", "pdbqt": "structure",
    "json": "json", "png": "image", "pdf": "report", "html": "report", "md": "report",
    "h5ad": "anndata", "h5": "hdf5", "npy": "array", "npz": "array",
}

WRITE_HINTS = {"w", "wb", "wt", "a", "ab", "x", "to_csv", "to_parquet", "write", "savefig", "dump", "to_excel", "imwrite"}


def _ext_of(path_str: str) -> str | None:
    base = path_str.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if "." not in base:
        return None
    ext = base.rsplit(".", 1)[-1].lower().strip("'\"")
    return ext if 1 <= len(ext) <= 6 else None


class _Visitor(ast.NodeVisitor):
    def __init__(self):
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.imports: set[str] = set()
        self.params: list[dict[str, Any]] = []

    def visit_Import(self, node):
        for a in node.names:
            self.imports.add(a.name.split(".")[0])
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module:
            self.imports.add(node.module.split(".")[0])
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if not self.params:  # outermost function only
            args = node.args.args
            defaults = [None] * (len(args) - len(node.args.defaults)) + list(node.args.defaults)
            for arg, default in zip(args, defaults):
                d = None
                if default is not None:
                    try:
                        d = ast.literal_eval(default)
                    except Exception:
                        d = ast.dump(default)[:30]
                self.params.append({
                    "name": arg.arg,
                    "default": d,
                    "annotation": ast.unparse(arg.annotation) if arg.annotation else None,
                })
        self.generic_visit(node)

    def visit_Call(self, node):
        func = ast.unparse(node.func) if node.func else ""
        is_write = any(h in func for h in WRITE_HINTS)
        is_open = func.endswith("open")
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                ext = _ext_of(arg.value)
                if ext:
                    if is_open and len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                        mode = str(node.args[1].value)
                        (self.writes if any(m in mode for m in "wax") else self.reads).add(ext)
                    elif is_write:
                        self.writes.add(ext)
                    elif "read" in func or "load" in func or is_open:
                        self.reads.add(ext)
        self.generic_visit(node)


def extract_ast_features(code: str) -> dict[str, Any]:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return {"ok": False}
    v = _Visitor()
    v.visit(tree)
    return {
        "ok": True,
        "params": v.params,
        "imports": sorted(v.imports),
        "reads_ext": sorted(v.reads),
        "writes_ext": sorted(v.writes),
        "reads_dtypes": sorted({EXT_DTYPE[e] for e in v.reads if e in EXT_DTYPE}),
        "writes_dtypes": sorted({EXT_DTYPE[e] for e in v.writes if e in EXT_DTYPE}),
    }
