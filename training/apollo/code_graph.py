"""Local AST code graph fallback. No project code is imported or executed."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import stat
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MAX_FILES = 5000
MAX_BYTES = 1_000_000
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", "node_modules", "dist", "build", "data", "runs", "graphify-out", "site-packages"}


def _expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _expr(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


class _Visitor(ast.NodeVisitor):
    def __init__(self):
        self.defs = []
        self.imports = []
        self.calls = []
        self.bases = []
        self.scope = []
        self.classes = []

    def _enter(self, node, kind):
        qname = ".".join(self.scope + [node.name])
        self.defs.append({"name": node.name, "qname": qname, "kind": kind,
                          "line": node.lineno, "class": self.classes[-1] if self.classes else None})
        self.scope.append(node.name)
        if kind == "class":
            self.classes.append(qname)
        return qname

    def _leave(self, kind):
        self.scope.pop()
        if kind == "class":
            self.classes.pop()

    def visit_ClassDef(self, node):
        qname = self._enter(node, "class")
        for base in node.bases:
            name = _expr(base)
            if name:
                self.bases.append({"class": qname, "base": name, "line": node.lineno})
        self.generic_visit(node)
        self._leave("class")

    def visit_FunctionDef(self, node):
        self._enter(node, "function")
        self.generic_visit(node)
        self._leave("function")

    def visit_AsyncFunctionDef(self, node):
        self._enter(node, "function")
        self.generic_visit(node)
        self._leave("function")

    def visit_Import(self, node):
        for alias in node.names:
            self.imports.append({"module": alias.name, "line": node.lineno})

    def visit_ImportFrom(self, node):
        self.imports.append({"module": node.module or "", "level": node.level,
                             "names": [x.name for x in node.names], "line": node.lineno})

    def visit_Call(self, node):
        name = _expr(node.func)
        if name:
            self.calls.append({"name": name.split(".")[-1],
                               "owner": ".".join(self.scope) if self.scope else None,
                               "class": self.classes[-1] if self.classes else None,
                               "self_call": isinstance(node.func, ast.Attribute)
                               and isinstance(node.func.value, ast.Name)
                               and node.func.value.id in {"self", "cls"},
                               "line": node.lineno})
        self.generic_visit(node)


def _read_source(path: Path, root: Path) -> bytes:
    rel = path.relative_to(root)
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY") or os.open not in os.supports_dir_fd:
        raise OSError("O_NOFOLLOW/dir_fd primitives unavailable; graph scan fails closed")
    dfd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fd = None
    try:
        for part in rel.parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
            os.close(dfd)
            dfd = child
        fd = os.open(rel.parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dfd)
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_BYTES:
            raise ValueError("source is not a regular file or exceeds size limit")
        chunks, remaining = [], MAX_BYTES + 1
        while remaining:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(fd)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("source changed during read")
        if len(raw) > MAX_BYTES:
            raise ValueError("source exceeds size limit")
        return raw
    finally:
        if fd is not None:
            os.close(fd)
        os.close(dfd)


def _module(path: Path) -> str:
    parts = list(path.with_suffix("").parts)
    if parts and parts[0] in {"src", "training"}:
        parts.pop(0)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_relative(source_module: str, source_path: Path, level: int, module: str) -> str:
    parts = source_module.split(".") if source_module else []
    if source_path.name != "__init__.py" and parts:
        parts.pop()
    parts = parts[:max(0, len(parts) - level + 1)]
    if module:
        parts.extend(module.split("."))
    return ".".join(parts)


def build_graph(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("project root must be a directory")
    paths, warnings = [], []
    for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
        base = Path(current)
        kept = []
        for name in dirs:
            if name.startswith(".") or name in SKIP_DIRS:
                continue
            candidate = base / name
            try:
                if stat.S_ISDIR(candidate.lstat().st_mode):
                    kept.append(name)
                else:
                    warnings.append(f"skipped symlink/non-directory: {candidate.relative_to(root)}")
            except OSError:
                warnings.append(f"cannot inspect directory: {candidate.relative_to(root)}")
        dirs[:] = kept
        for name in names:
            p = base / name
            if p.suffix not in {".py", ".pyi"}:
                continue
            try:
                if not stat.S_ISREG(p.lstat().st_mode):
                    warnings.append(f"skipped symlink/non-file: {p.relative_to(root)}")
                    continue
            except OSError:
                continue
            paths.append(p)
            if len(paths) > MAX_FILES:
                raise ValueError("project exceeds file scan limit")
    parsed, modules, file_hashes = {}, {}, []
    for path in sorted(paths):
        rel = path.relative_to(root).as_posix()
        try:
            raw = _read_source(path, root)
            digest = hashlib.sha256(raw).hexdigest()
            # Hash readable candidates even when Python syntax is temporarily invalid.
            file_hashes.append((rel, digest))
            text = raw.decode("utf-8", errors="strict")
            tree = ast.parse(text, filename=rel)
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as exc:
            warnings.append(f"skipped {rel}: {type(exc).__name__}")
            continue
        module = _module(Path(rel))
        if module:
            modules.setdefault(module, []).append(rel)
        visitor = _Visitor()
        visitor.visit(tree)
        parsed[rel] = {"module": module, "visitor": visitor, "sha256": digest, "size": len(raw)}

    nodes, edges, defs_by_name = {}, {}, {}
    def add_node(key, **data):
        nodes.setdefault(key, {"id": key, **data})
    def add_edge(a, b, relation, evidence, inferred=False):
        key = (a, b, relation, evidence)
        edges[key] = {"source": a, "target": b, "relation": relation,
                      "status": "INFERRED" if inferred else "EXTRACTED",
                      "confidence": "low" if inferred else "high", "evidence": evidence}

    def add_ambiguous_import(source_rel, line, module_name, candidates):
        candidate_paths = sorted({str(candidate) for candidate in candidates})
        ambiguous_id = f"ambiguous_import:{source_rel}:{line}:{module_name}"
        add_node(ambiguous_id, kind="ambiguous_import", name=module_name,
                 module=module_name, path=source_rel, line=line,
                 candidates=candidate_paths)
        evidence = f"{source_rel}:{line} module={module_name}"
        key = ("file:" + source_rel, ambiguous_id, "ambiguous_import", evidence)
        edges[key] = {
            "source": "file:" + source_rel,
            "target": ambiguous_id,
            "relation": "ambiguous_import",
            "status": "AMBIGUOUS",
            "confidence": "none",
            "evidence": evidence,
            "candidates": candidate_paths,
        }
        return ambiguous_id

    for rel, item in parsed.items():
        f_id = "file:" + rel
        add_node(f_id, kind="file", path=rel, module=item["module"], sha256=item["sha256"])
        for d in item["visitor"].defs:
            d["id"] = f"symbol:{rel}::{d['qname']}"
            add_node(d["id"], kind=d["kind"], name=d["name"], qualified_name=d["qname"],
                     path=rel, line=d["line"])
            add_edge(f_id, d["id"], "defines", f"{rel}:{d['line']}")
            defs_by_name.setdefault(d["name"], []).append((rel, d))

    for rel, item in parsed.items():
        f_id = "file:" + rel
        for imp in item["visitor"].imports:
            module = imp["module"]
            if imp.get("level"):
                module = _resolve_relative(item["module"], Path(rel), imp["level"], module)
            module_candidates = sorted(set(modules.get(module, [])))
            if not module_candidates and module + ".__init__" in modules:
                module_candidates = sorted(set(modules[module + ".__init__"]))
            names = imp.get("names", [])
            target = module_candidates[0] if len(module_candidates) == 1 else None

            if imp.get("level") and not imp.get("module"):
                # "from . import helper" has two Python-level possibilities:
                # a package attribute re-exported from __init__.py, or a child module.
                # Never collapse multiple filesystem candidates to one target.
                if len(module_candidates) > 1:
                    add_ambiguous_import(rel, imp["line"], module or ".", module_candidates)
                    continue
                package_target = target
                if package_target:
                    add_edge(f_id, "file:" + package_target, "imports",
                             f"{rel}:{imp['line']} package={module}")

                for name in names:
                    child_module = f"{module}.{name}" if module else name
                    child_candidates = sorted(set(modules.get(child_module, [])))
                    if len(child_candidates) > 1:
                        add_ambiguous_import(
                            rel, imp["line"], child_module, child_candidates
                        )
                        continue
                    if len(child_candidates) == 1:
                        # A package attribute can shadow a same-named submodule.
                        add_edge(
                            f_id, "file:" + child_candidates[0], "imports_submodule",
                            f"{rel}:{imp['line']} from={module or '.'} import {name}",
                            True,
                        )
                        continue

                    exports = [
                        definition["id"]
                        for target_file, definition in defs_by_name.get(name, [])
                        if package_target and target_file == package_target
                    ]
                    if len(exports) == 1:
                        add_edge(f_id, exports[0], "imports_symbol",
                                 f"{rel}:{imp['line']} package export={name}")
                    elif len(exports) > 1:
                        add_ambiguous_import(
                            rel, imp["line"], f"{module or '.'}.{name}", exports
                        )
                    else:
                        unresolved_name = f"{module}.{name}" if module else name
                        external = "external:" + unresolved_name
                        add_node(external, kind="external_or_unresolved_module",
                                 name=unresolved_name)
                        add_edge(f_id, external, "imports_submodule",
                                 f"{rel}:{imp['line']} unresolved relative child={name}", True)
                continue

            if len(module_candidates) > 1:
                add_ambiguous_import(rel, imp["line"], module, module_candidates)
                continue

            if target:
                add_edge(f_id, "file:" + target, "imports", f"{rel}:{imp['line']}")
            else:
                external = "external:" + (module or "<relative>")
                add_node(external, kind="external_or_unresolved_module", name=module)
                add_edge(f_id, external, "imports", f"{rel}:{imp['line']}")

            if target:
                for name in names:
                    symbols = [
                        definition["id"]
                        for target_file, definition in defs_by_name.get(name, [])
                        if target_file == target
                    ]
                    if len(symbols) == 1:
                        add_edge(f_id, symbols[0], "imports_symbol",
                                 f"{rel}:{imp['line']}")
                    elif len(symbols) > 1:
                        add_ambiguous_import(
                            rel, imp["line"], f"{module}.{name}", symbols
                        )

        for base in item["visitor"].bases:
            base_name = base["base"].split(".")[-1]
            owner = next((d for d in item["visitor"].defs if d["qname"] == base["class"]), None)
            if not owner:
                continue
            reference_id = "reference:" + base["base"]
            add_node(reference_id, kind="base_reference", name=base["base"])
            add_edge(owner["id"], reference_id, "declares_base", f"{rel}:{base['line']}")
            matches = [x for x in defs_by_name.get(base_name, []) if x[1]["kind"] == "class"]
            for _, candidate in matches:
                add_edge(owner["id"], candidate["id"], "possible_inheritance",
                         f"{rel}:{base['line']} base={base['base']}", True)

        for call in item["visitor"].calls:
            owner = next((d for d in item["visitor"].defs if d["qname"] == call["owner"]), None)
            if not owner:
                continue
            matches = defs_by_name.get(call["name"], [])
            if call["self_call"] and call["class"]:
                local = [x for x in matches if x[0] == rel and x[1].get("class") == call["class"]]
                if len(local) == 1:
                    add_edge(owner["id"], local[0][1]["id"], "calls", f"{rel}:{call['line']} self/cls call")
            else:
                for _, candidate in matches:
                    add_edge(owner["id"], candidate["id"], "possible_call", f"{rel}:{call['line']} name={call['name']}", True)

    fp = hashlib.sha256("\n".join(f"{p}:{h}" for p, h in sorted(file_hashes)).encode()).hexdigest()
    return {"schema_version": SCHEMA_VERSION, "generator": "apollo-local-ast-fallback",
            "generated_at": time.time(), "project_root": str(root), "project_fingerprint": fp,
            "file_count": len(parsed), "node_count": len(nodes), "edge_count": len(edges),
            "warnings": warnings[:500], "nodes": sorted(nodes.values(), key=lambda x: x["id"]),
            "edges": sorted(edges.values(), key=lambda x: (x["source"], x["relation"], x["target"]))}


def save_graph(graph: dict[str, Any], path: str | Path) -> Path:
    dest = Path(path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(dest.parent, 0o700)
    fd, temp = tempfile.mkstemp(prefix=".apollo-graph-", dir=str(dest.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(graph, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, dest)
        os.chmod(dest, 0o600)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return dest


def load_graph(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION or not isinstance(value.get("nodes"), list) or not isinstance(value.get("edges"), list):
        raise ValueError("graph missing or unsupported schema")
    return value


def _score(node: dict[str, Any], terms: list[str]) -> int:
    name = str(node.get("name", "")).casefold()
    text = " ".join(str(node.get(k, "")) for k in ("name", "qualified_name", "path", "module")).casefold()
    return sum((3 if term in name else 1) for term in terms if term in text)


def query_graph(graph: dict[str, Any], query: str, limit: int = 10) -> dict[str, Any]:
    terms = [x for x in re.findall(r"[\w.-]+", query.casefold()) if len(x) > 1]
    ranked = sorted(((_score(n, terms), n) for n in graph["nodes"]), key=lambda x: (-x[0], x[1]["id"]))
    matches = [n for score, n in ranked if score][:max(1, min(limit, 30))]
    ids = {n["id"] for n in matches}
    edges = [e for e in graph["edges"] if e["source"] in ids or e["target"] in ids][:120]
    return {"matches": matches, "edges": edges}


def locate_files(graph: dict[str, Any], query: str, limit: int = 20) -> list[str]:
    terms = [x for x in re.findall(r"[\w.-]+", query.casefold()) if len(x) > 1]
    scores = {n.get("path", ""): _score(n, terms) for n in graph["nodes"] if n.get("kind") == "file"}
    for node in graph["nodes"]:
        if node.get("kind") in {"class", "function"}:
            path = node.get("path", "")
            scores[path] = max(scores.get(path, 0), _score(node, terms))
    return [path for path, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])) if score][:max(1, min(limit, 50))]


def impact_analysis(graph: dict[str, Any], path: str) -> dict[str, Any]:
    """Analyze one file path; basename collisions are reported instead of combined."""
    path = path.replace("\\", "/").removeprefix("file:").removeprefix("./").strip("/")
    if not path:
        return {"found": False, "ambiguous": False, "matched_paths": [],
                "extracted": [], "inferred": []}
    file_nodes = [n for n in graph["nodes"] if n.get("kind") == "file"]
    exact = [n for n in file_nodes if n.get("path") == path]
    matches = exact or [n for n in file_nodes
                        if n.get("path", "").endswith("/" + path) or n.get("path") == path]
    matched_paths = sorted({n.get("path", "") for n in matches})
    if not matches:
        return {"found": False, "ambiguous": False, "matched_paths": [],
                "extracted": [], "inferred": [], "ambiguous_edges": []}
    if len(matched_paths) > 1:
        return {"found": True, "ambiguous": True, "matched_paths": matched_paths,
                "extracted": [], "inferred": [], "ambiguous_edges": []}
    selected_path = matched_paths[0]
    selected_nodes = [n for n in graph["nodes"] if n.get("path") == selected_path]
    ids = {n["id"] for n in selected_nodes}
    edges = [e for e in graph["edges"] if e["source"] in ids or e["target"] in ids]
    ambiguous_edges = [
        edge for edge in graph["edges"]
        if edge["status"] == "AMBIGUOUS"
        and (
            edge["source"] in ids
            or edge["target"] in ids
            or selected_path in edge.get("candidates", [])
        )
    ]
    return {"found": True, "ambiguous": False, "matched_paths": matched_paths,
            "extracted": [e for e in edges if e["status"] == "EXTRACTED"],
            "inferred": [e for e in edges if e["status"] == "INFERRED"],
            "ambiguous_edges": ambiguous_edges}


class GraphStaleError(ValueError):
    """Raised when a saved AST map no longer describes the current source tree."""


def ensure_graph_current(graph: dict[str, Any], project_root: str | Path) -> dict[str, Any]:
    """Fail closed unless the map fingerprint matches a fresh scan of the source tree."""
    root = Path(project_root).expanduser().resolve(strict=True)
    try:
        recorded = Path(graph.get("project_root")).expanduser().resolve(strict=True)
    except (TypeError, OSError, ValueError):
        raise GraphStaleError("mapa sem raiz de projeto verificável") from None
    if recorded != root:
        raise GraphStaleError("a raiz configurada não corresponde à raiz registrada no mapa")
    current = build_graph(root)
    if current["project_fingerprint"] != graph.get("project_fingerprint"):
        raise GraphStaleError("o fingerprint do projeto mudou desde a criação do mapa")
    return graph


def task_context(graph: dict[str, Any] | None, task: str, limit: int = 1800) -> str:
    if graph is None:
        return "Grafo local indisponível; use leitura direta dos arquivos e não assuma relações."
    result = query_graph(graph, task, limit=8)
    lines = [f"Grafo AST local: {graph['file_count']} arquivos; fingerprint {graph['project_fingerprint'][:16]}.",
             "EXTRACTED = sintaxe observada; INFERRED = hipótese de resolução por nome. Confira fonte e linha antes de afirmar."]
    for node in result["matches"]:
        lines.append(f"NÓ {node.get('kind')}: {node.get('qualified_name') or node.get('path')} ({node.get('path')}:{node.get('line', 1)})")
    for edge in result["edges"]:
        lines.append(f"{edge['status']} {edge['relation']}: {edge['source']} -> {edge['target']} [{edge['evidence']}]")
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit - 20] + "\n[truncado]"


def graph_file_for(home: str | Path, project_root: str | Path) -> Path:
    root = Path(project_root).expanduser().resolve()
    key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:20]
    return Path(home).expanduser() / "code_graphs" / key / "graph.json"
