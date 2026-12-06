"""Extract semantic signals from embedded script source code.

Bespoke `sys:script` nodes carry their full Python source inside the runbook.
Their labels alone are thin embedding material, but the code reveals domain
(imports), data contract (file extensions read/written), and intent (path
fragments). This module distills those into text appended to the node's
embedding text — cheap structural extraction, no LLM required.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

_IMPORT_RE = re.compile(r"^\s*(?:import|from)\s+([A-Za-z0-9_]+)", re.MULTILINE)
_EXT_RE = re.compile(r"\.(csv|tsv|txt|json|png|pdf|svg|sdf|pdb|pdbqt|fastq|fasta|fq|fa|bam|sam|vcf|bcf|h5ad|h5|hdf5|bed|gtf|gff|xlsx|parquet|npy|npz|xml|yaml|yml|mzml|mzxml|fastq\.gz)\b", re.IGNORECASE)
_PATH_RE = re.compile(r"[\"']((?:data|out)/[A-Za-z0-9_\-/]+?)[\"']")
_DEF_RE = re.compile(r"def (\w+)\s*\(([^)]*)\)")

_PACKAGE_ALIASES = {
    "sklearn": "scikit-learn machine learning",
    "cv2": "opencv image processing",
    "scanpy": "single-cell analysis",
    "anndata": "single-cell data",
    "rdkit": "cheminformatics molecules",
    "pysam": "sequencing reads alignment",
    "Bio": "biopython biological sequences",
    "torch": "deep learning",
    "tensorflow": "deep learning",
    "xgboost": "gradient boosting",
    "statsmodels": "statistics",
}


def extract_code_features(code: str) -> dict[str, list[str]]:
    packages = []
    for match in _IMPORT_RE.finditer(code):
        pkg = match.group(1)
        if pkg not in ("os", "sys", "re", "json", "math", "time", "io", "collections", "pathlib", "typing", "subprocess", "shutil", "tempfile", "warnings", "itertools", "functools", "copy", "pickle", "csv", "gzip", "random", "hashlib", "glob", "traceback", "abc", "enum", "datetime", "textwrap", "base64", "struct", "sqlite3", "logging", "contextlib"):
            packages.append(pkg)
    # ubiquitous packages/extensions carry no discriminative signal — nearly
    # every script uses numpy/pandas/os-adjacent tooling, and csv is universal.
    discriminative = {
        pkg for pkg in packages
        if pkg not in ("numpy", "pandas", "matplotlib", "seaborn", "scipy", "requests", "PIL", "plt")
    }
    packages = sorted(discriminative)
    extensions = sorted(
        {m.group(1).lower().replace("fastq.gz", "fastq") for m in _EXT_RE.finditer(code)}
        - {"csv", "txt", "json"}
    )
    path_tokens: list[str] = []
    for match in _PATH_RE.finditer(code):
        parts = [p for p in match.group(1).split("/") if p and not p.startswith(".")][:4]
        path_tokens.extend(parts[1:3])
    sig = _DEF_RE.search(code)
    params = []
    if sig:
        params = [
            p.split("=")[0].strip() for p in sig.group(2).split(",")
            if p.strip() and p.split("=")[0].strip() not in ("out_dir", "out_csv", "seed", "n", "out_prefix", "output_prefix", "out")
        ][:12]
    return {
        "packages": sorted(set(packages)),
        "extensions": extensions,
        "path_tokens": sorted(set(path_tokens)),
        "params": params,
    }


def code_features_text(code: str) -> str:
    feats = extract_code_features(code)
    parts: list[str] = []
    if feats["packages"]:
        expanded = []
        for pkg in feats["packages"]:
            expanded.append(_PACKAGE_ALIASES.get(pkg, pkg))
        parts.append("uses " + " ".join(expanded))
    if feats["extensions"]:
        parts.append("handles " + " ".join(feats["extensions"]) + " files")
    if feats["path_tokens"]:
        parts.append("works with " + " ".join(feats["path_tokens"]))
    if feats["params"]:
        parts.append("parameters " + " ".join(feats["params"]))
    return ". ".join(parts)


def collect_script_code(docs: list[Any]) -> dict[str, str]:
    """Map script semantic type -> representative embedded source code."""
    code_by_type: dict[str, Counter] = {}
    for doc in docs:
        for node in doc.nodes:
            node_type = node.semantic_type
            if not node_type.startswith("sys:script:"):
                continue
            code = str((node.params or {}).get("code") or "")
            if not code.strip():
                continue
            if node_type not in code_by_type:
                code_by_type[node_type] = Counter()
            code_by_type[node_type][code] += 1
    return {t: counts.most_common(1)[0][0] for t, counts in code_by_type.items()}


def augment_registry_with_code(registry: dict[str, dict[str, Any]], code_by_type: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Return a copy of the registry with code-derived text appended to embedding_text."""
    augmented = {}
    for node_type, entry in registry.items():
        entry = dict(entry)
        code = code_by_type.get(node_type)
        if code:
            addition = code_features_text(code)
            if addition:
                base = str(entry.get("embedding_text") or entry.get("text") or "")
                entry["embedding_text"] = (base + " " + addition).strip()
                entry["text"] = entry["embedding_text"]
        augmented[node_type] = entry
    return augmented
