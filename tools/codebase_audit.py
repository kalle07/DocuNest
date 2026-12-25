"""Generate a review-oriented static audit of InvenLens's GUI/backend wiring.

The audit intentionally reports exception/fallback and unused-code candidates;
it never changes application behavior or declares a fallback defective solely
because it catches an exception.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable


@dataclass(frozen=True)
class ExceptionFinding:
    path: str
    line: int
    owner: str
    exception_type: str
    category: str
    excerpt: str
    layer: str


class _HtmlInventory(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.scripts: list[str] = []
        self.stylesheets: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        element_id = values.get("id")
        if element_id:
            self.ids.append(element_id)
        src = values.get("src") or ""
        href = values.get("href") or ""
        if tag == "script" and src.startswith("/static/js/"):
            self.scripts.append(src.split("?", 1)[0].rsplit("/", 1)[-1])
        elif tag == "link" and values.get("rel") == "stylesheet" and href.startswith("/static/"):
            self.stylesheets.append(href.split("?", 1)[0])


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }


def _owner_name(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    current = node
    names: list[str] = []
    while current in parents:
        current = parents[current]
        if isinstance(current, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(current.name)
    return ".".join(reversed(names)) or "<module>"


def _scope_nodes(node: ast.AST) -> Iterable[ast.AST]:
    """Walk one execution scope without treating nested function bodies as handlers."""
    stack = list(getattr(node, "body", []))
    while stack:
        current = stack.pop()
        yield current
        if current is not node and isinstance(
            current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            continue
        stack.extend(ast.iter_child_nodes(current))


def _contains_log_call(node: ast.AST) -> bool:
    log_methods = {"debug", "info", "warning", "error", "exception", "critical"}
    return any(
        isinstance(item, ast.Call)
        and isinstance(item.func, ast.Attribute)
        and item.func.attr in log_methods
        for item in _scope_nodes(node)
    )


def classify_exception_handler(handler: ast.ExceptHandler) -> str:
    """Classify an except handler by its observable behavior, conservatively."""
    nodes = list(_scope_nodes(handler))
    if any(
        isinstance(item, ast.Call)
        and isinstance(item.func, ast.Name)
        and item.func.id == "HTTPException"
        for item in nodes
    ):
        return "HTTP error response"
    if _contains_log_call(handler) or any(
        isinstance(item, ast.Call)
        and isinstance(item.func, ast.Name)
        and item.func.id == "print"
        for item in nodes
    ):
        return "logged fallback or cleanup"
    if any(isinstance(item, ast.Raise) for item in nodes):
        return "re-raises / error propagated"
    if any(isinstance(item, ast.Return) for item in nodes):
        return "returns a default or error response"
    source_text = ast.unparse(handler)
    if re.search(
        r"\b(?:errors|failures|steps|reason|load_error|error_message|error_payload)\b"
        r"|\b[A-Za-z_]\w*_(?:errors|failures)\b",
        source_text,
    ) or re.search(r"\b(?:append|extend|update)\s*\(", source_text):
        return "records failure or diagnostic state"
    if any(isinstance(item, ast.Pass) for item in nodes) or len(handler.body) == 0:
        return "suppresses exception"
    return "inspect: no obvious log, raise, or response"


def _is_broad_handler(node: ast.ExceptHandler) -> bool:
    if node.type is None:
        return True
    return any(
        isinstance(item, ast.Name) and item.id in {"Exception", "BaseException"}
        for item in ast.walk(node.type)
    )


def collect_python_exception_findings(
    root: Path, *, broad_only: bool = True
) -> list[ExceptionFinding]:
    """Collect all (or only broad) Python handlers in the application and parser."""
    findings: list[ExceptionFinding] = []
    for path in sorted((root / "backend").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8-sig")
        lines = source.splitlines()
        tree = ast.parse(source)
        parents = _parent_map(tree)
        layer = "PDF parser" if "pdf_parser" in path.parts else "application backend"
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if broad_only and not _is_broad_handler(node):
                continue
            exception_name = ast.unparse(node.type) if node.type is not None else "bare"
            end = getattr(node, "end_lineno", node.lineno)
            excerpt = " ".join(line.strip() for line in lines[node.lineno - 1 : end])
            findings.append(ExceptionFinding(
                path=_relative(path, root),
                line=node.lineno,
                owner=_owner_name(node, parents),
                exception_type=exception_name,
                category=classify_exception_handler(node),
                excerpt=excerpt[:320],
                layer=layer,
            ))
    return findings


def _extract_braced_block(source: str, opening: int) -> tuple[str, int]:
    """Find a JS brace block while ignoring braces inside comments/quoted strings."""
    depth = 0
    index = opening
    state = "normal"
    quote = ""
    escaped = False
    start = opening + 1
    while index < len(source):
        char = source[index]
        next_char = source[index + 1] if index + 1 < len(source) else ""
        if state == "line-comment":
            if char == "\n":
                state = "normal"
        elif state == "block-comment":
            if char == "*" and next_char == "/":
                state = "normal"
                index += 1
        elif state == "string":
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                state = "normal"
        else:
            if char == "/" and next_char == "/":
                state = "line-comment"
                index += 1
            elif char == "/" and next_char == "*":
                state = "block-comment"
                index += 1
            elif char in {"'", '"', "`"}:
                state = "string"
                quote = char
                escaped = False
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return source[start:index], index + 1
        index += 1
    return source[start:], len(source)


def _classify_javascript_catch(body: str) -> str:
    if re.search(r"\bthrow\b", body):
        return "rethrows / propagates"
    if re.search(r"\b(console\.(?:warn|error|log)|logger\.(?:warn|error|info)|showAppToast)\b", body):
        return "logs or reports"
    if re.search(r"\breturn\b", body):
        return "returns default or error"
    if not body.strip() or re.fullmatch(r"\s*\/\*.*?\*\/\s*", body, re.DOTALL):
        return "empty / suppressed"
    return "fallback or cleanup; inspect"


def collect_javascript_catches(root: Path) -> list[dict[str, str | int | bool]]:
    """Find JS catch clauses, their classification and whether their variable is read."""
    results: list[dict[str, str | int | bool]] = []
    pattern = re.compile(r"\bcatch\s*(?:\(\s*([A-Za-z_$][\w$]*)\s*\))?\s*\{")
    for path in sorted((root / "frontend" / "static" / "js").glob("*.js")):
        source = path.read_text(encoding="utf-8")
        for match in pattern.finditer(source):
            variable = match.group(1) or ""
            opening = match.end() - 1
            body, end = _extract_braced_block(source, opening)
            used = bool(variable and re.search(rf"\b{re.escape(variable)}\b", body))
            excerpt = " ".join(line.strip() for line in body.splitlines())[:320]
            category = _classify_javascript_catch(body)
            results.append({
                "path": _relative(path, root),
                "line": source.count("\n", 0, match.start()) + 1,
                "variable": variable or "<none>",
                "variable_used": used,
                "category": category,
                "likely_ignored": category == "empty / suppressed",
                "excerpt": excerpt,
                "end_offset": end,
            })
    return results


def collect_unused_frontend_functions(root: Path) -> list[dict[str, str | int]]:
    """Find JS function declarations with no other textual reference.

    This is a conservative candidate scan, not proof of dead code: dynamic
    property access and generated callbacks can evade simple identifier counts.
    HTML is included so inline event handlers are counted as references.
    """
    source_paths = sorted((root / "frontend" / "static" / "js").glob("*.js"))
    html_path = root / "frontend" / "index.html"
    sources = {path: path.read_text(encoding="utf-8") for path in source_paths}
    combined = "\n".join(sources.values())
    if html_path.is_file():
        combined += "\n" + html_path.read_text(encoding="utf-8")
    identifier_counts = Counter(re.findall(r"[A-Za-z_$][A-Za-z0-9_$]*", combined))
    declarations: list[dict[str, str | int]] = []
    pattern = re.compile(r"(?m)^\s*(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(")
    for path, source in sources.items():
        for match in pattern.finditer(source):
            name = match.group(1)
            if identifier_counts[name] == 1:
                declarations.append({
                    "path": _relative(path, root),
                    "line": source.count("\n", 0, match.start()) + 1,
                    "name": name,
                })
    return declarations


def collect_unused_private_definitions(root: Path) -> list[dict[str, str | int]]:
    """Return likely-unreferenced private top-level application backend definitions."""
    source_paths = [
        path for path in (root / "backend").rglob("*.py")
        if "pdf_parser" not in path.parts and "__pycache__" not in path.parts
    ]
    all_source = "\n".join(path.read_text(encoding="utf-8-sig") for path in source_paths)
    identifier_counts = Counter(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", all_source))
    findings: list[dict[str, str | int]] = []
    for path in source_paths:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if not node.name.startswith("_") or node.name.startswith("__"):
                continue
            occurrences = identifier_counts[node.name]
            if occurrences <= 1:
                findings.append({
                    "path": _relative(path, root),
                    "line": node.lineno,
                    "name": node.name,
                    "kind": type(node).__name__,
                })
    return findings


def collect_unused_imports(root: Path) -> list[dict[str, str | int]]:
    """Find local unused-import candidates, excluding explicit compatibility façades.

    Imports in these modules intentionally re-export symbols or provide public
    package/module attributes, so a local Name-load check would be misleading.
    """
    compatibility_facades = {
        "backend/server.py",
        "backend/knowledge.py",
        "backend/knowledge_common.py",
        "backend/model/gguf_inspector.py",
    }
    findings: list[dict[str, str | int]] = []
    for path in sorted((root / "backend").rglob("*.py")):
        relative = _relative(path, root)
        if "__pycache__" in path.parts or "pdf_parser" in path.parts:
            continue
        if path.name == "__init__.py" or relative in compatibility_facades:
            continue
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        loaded = {
            node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        exported = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(target, ast.Name) and target.id == "__all__" for target in targets):
                    value = node.value
                    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                        exported.update(item.value for item in value.elts if isinstance(item, ast.Constant) and isinstance(item.value, str))
        for node in ast.walk(tree):
            imports: list[tuple[str, str]] = []
            if isinstance(node, ast.Import):
                imports.extend((alias.asname or alias.name.split(".")[0], alias.name) for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.extend((alias.asname or alias.name, alias.name) for alias in node.names if alias.name != "*")
            for bound, original in imports:
                if bound == "annotations" or bound in loaded or bound in exported:
                    continue
                findings.append({
                    "path": relative,
                    "line": node.lineno,
                    "name": bound,
                    "imported": original,
                })
    return findings


def _frontend_inventory(root: Path) -> dict[str, object]:
    html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    parser = _HtmlInventory()
    parser.feed(html)
    js_root = root / "frontend" / "static" / "js"
    loaded = set(parser.scripts)
    on_disk = {path.name for path in js_root.glob("*.js")}
    ids = set(parser.ids)
    generated_ids: set[str] = set()
    referenced_ids: set[str] = set()
    for path in js_root.glob("*.js"):
        source = path.read_text(encoding="utf-8")
        generated_ids.update(re.findall(r"\bid\s*=\s*['\"]([A-Za-z][A-Za-z0-9_-]*)['\"]", source))
        referenced_ids.update(re.findall(
            r"(?:getElementById\s*\(\s*['\"`]|querySelector(?:All)?\s*\(\s*['\"`]#)([A-Za-z][A-Za-z0-9_-]*)",
            source,
        ))
    deps: list[tuple[str, str, str]] = []
    declarations: dict[str, tuple[str, int]] = {}
    declaration_pattern = re.compile(
        r"^(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(|^(?:const|let|var)\s+([A-Za-z_$][\w$]*)\b",
        re.MULTILINE,
    )
    script_sources = {name: (js_root / name).read_text(encoding="utf-8") for name in parser.scripts}
    script_identifiers = {
        name: set(re.findall(r"[A-Za-z_$][\w$]*", source))
        for name, source in script_sources.items()
    }
    for index, name in enumerate(parser.scripts):
        for match in declaration_pattern.finditer(script_sources[name]):
            symbol = match.group(1) or match.group(2)
            declarations[symbol] = (name, index)
    for symbol, (provider, provider_index) in declarations.items():
        for consumer_index, consumer in enumerate(parser.scripts):
            if provider_index != consumer_index and symbol in script_identifiers[consumer]:
                deps.append((symbol, provider, consumer))
    dependencies = sorted(set(deps))
    script_index = {name: index for index, name in enumerate(parser.scripts)}
    forward_dependencies = [
        item for item in dependencies if script_index[item[1]] > script_index[item[2]]
    ]
    return {
        "script_order": parser.scripts,
        "scripts_on_disk": sorted(on_disk),
        "scripts_missing_from_html": sorted(on_disk - loaded),
        "html_refs_missing_on_disk": sorted(loaded - on_disk),
        "html_id_count": len(parser.ids),
        "duplicate_html_ids": sorted({item for item in parser.ids if parser.ids.count(item) > 1}),
        "selector_refs_missing": sorted(referenced_ids - ids - generated_ids),
        "cross_script_dependencies": dependencies,
        "forward_script_dependencies": forward_dependencies,
        "versioned_local_stylesheets": parser.stylesheets,
    }


def _test_inventory(root: Path) -> tuple[int, int, int]:
    test_files = list((root / "tests").glob("test_*.py"))
    functions = methods = 0
    for path in test_files:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        class_ranges = [
            (node.lineno, getattr(node, "end_lineno", node.lineno))
            for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
        ]
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test_"):
                continue
            if any(start <= node.lineno <= end for start, end in class_ranges):
                methods += 1
            else:
                functions += 1
    return len(test_files), functions, methods


def _group_dependencies(dependencies: list[tuple[str, str, str]]) -> list[tuple[str, str, list[str]]]:
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    for symbol, provider, consumer in dependencies:
        grouped[(consumer, provider)].add(symbol)
    return [
        (consumer, provider, sorted(symbols))
        for (consumer, provider), symbols in sorted(grouped.items())
    ]


def _pytest_case_count(root: Path) -> int | None:
    """Return pytest's collected case count without relying on AST estimates."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = f"{result.stdout}\n{result.stderr}"
    match = re.search(r"(?m)^\s*(\d+) tests? collected(?: in [^\r\n]+)?\s*$", output)
    return int(match.group(1)) if match else None


def build_audit_report(root: Path) -> str:
    root = root.resolve()
    test_files, test_functions, test_methods = _test_inventory(root)
    collected_cases = _pytest_case_count(root)
    frontend = _frontend_inventory(root)
    all_exceptions = collect_python_exception_findings(root, broad_only=False)
    broad_exceptions = collect_python_exception_findings(root, broad_only=True)
    application_exceptions = [item for item in all_exceptions if item.layer == "application backend"]
    parser_exceptions = [item for item in all_exceptions if item.layer == "PDF parser"]
    broad_application = [item for item in broad_exceptions if item.layer == "application backend"]
    broad_parser = [item for item in broad_exceptions if item.layer == "PDF parser"]
    broad_counts = Counter(item.category for item in broad_application)
    js_catches = collect_javascript_catches(root)
    js_review = [item for item in js_catches if item["category"] in {"empty / suppressed", "returns default or error", "fallback or cleanup; inspect"}]
    unused_private = collect_unused_private_definitions(root)
    unused_imports = collect_unused_imports(root)
    unused_frontend = collect_unused_frontend_functions(root)
    dependencies = frontend["cross_script_dependencies"]
    forward_dependencies = frontend["forward_script_dependencies"]
    dependency_groups = _group_dependencies(dependencies)
    forward_groups = _group_dependencies(forward_dependencies)

    lines = [
        "# InvenLens codebase audit",
        "",
        "Generated by `tools/codebase_audit.py`. Static inspection only; findings are review candidates, not automatic defect claims.",
        "",
        "## Existing automated test inventory",
        "",
        f"- Pytest modules: **{test_files}**.",
        "- Pytest cases collected at audit time: "
        + (f"**{collected_cases}**" if collected_cases is not None else "**unavailable**")
        + " (from `pytest --collect-only -q`).",
        f"- Test function/method declarations found by AST: **{test_functions + test_methods}** ({test_functions} module-level, {test_methods} class methods). This AST count does not include parametrized expansions.",
        "- Existing checks cover: import-cycle constraints; shared lock ownership; app-owned session/Knowledge state; API path/method mapping; frontend DOM IDs and script/CSS order; FastAPI TestClient workflows; session persistence/transfers; model load/unload; RAG/retrieval/plagiarism; ingestion; attachments; storage; operation coordination and diagnostics.",
        "- Frontend tests are mainly static source/contract tests and focused Node tests with mocked DOM behavior. They are not a full Chromium/Firefox end-to-end run of every workflow.",
        "",
        "## Frontend and cross-script wiring",
        "",
        f"- HTML loads **{len(frontend['script_order'])}** local JavaScript modules; all present on disk: **{not frontend['scripts_missing_from_html'] and not frontend['html_refs_missing_on_disk']}**.",
        f"- Static HTML IDs: **{frontend['html_id_count']}**; duplicate IDs: **{len(frontend['duplicate_html_ids'])}**.",
        f"- Literal selector references missing from both static HTML and script-generated IDs: **{len(frontend['selector_refs_missing'])}**.",
        f"- Cross-script global symbol references detected heuristically: **{len(dependencies)}**, grouped into **{len(dependency_groups)}** consumer/provider pairs.",
        f"- Potential forward-load references: **{len(forward_dependencies)}** symbols in **{len(forward_groups)}** consumer/provider pairs.",
        "- These are classic scripts sharing a legacy global lexical scope, not isolated ES modules. A combined-bundle syntax check is important for duplicate top-level `let`/`const` bindings.",
        "- Dependency scanning detects identifier names in source (including comments/strings); it does not resolve lexical scope or prove that a call happens before the provider loads. A later provider can be safe when called from a user event after page initialization.",
        "",
        "### Cross-script dependency pairs (consumer → provider)",
        "",
    ]
    for consumer, provider, symbols in dependency_groups:
        suffix = ", ".join(f"`{symbol}`" for symbol in symbols[:12])
        if len(symbols) > 12:
            suffix += f", … (+{len(symbols) - 12} more)"
        lines.append(f"- `{consumer}` → `{provider}`: {suffix}.")
    if not dependency_groups:
        lines.append("- None detected.")
    lines.extend(["", "### Forward-load dependency pairs requiring timing review", ""])
    for consumer, provider, symbols in forward_groups:
        lines.append(f"- `{consumer}` references later-loaded `{provider}`: " + ", ".join(f"`{item}`" for item in symbols) + ".")
    if not forward_groups:
        lines.append("- None detected.")

    lines.extend([
        "",
        "## Python exception and fallback inventory",
        "",
        f"- All Python `except` clauses in application backend: **{len(application_exceptions)}**.",
        f"- All Python `except` clauses in PDF parser (separate ownership boundary): **{len(parser_exceptions)}**.",
        f"- Broad backend handlers (`Exception`, `BaseException`, bare): **{len(broad_application)}**.",
        f"- Broad PDF parser handlers: **{len(broad_parser)}**.",
        "- A complete location/type/category/excerpt inventory is included in `CODEBASE_FALLBACK_INVENTORY_2026-12-22.csv`.",
        "- Categories describe visible code shape; they do not prove that the branch runs or that the fallback is wrong.",
        "",
        "### Broad backend handlers by visible behavior",
        "",
    ])
    for category, count in sorted(broad_counts.items()):
        lines.append(f"- {category}: **{count}**")

    review_categories = {
        "suppresses exception",
        "returns a default or error response",
        "inspect: no obvious log, raise, or response",
    }
    broad_review = [item for item in broad_application if item.category in review_categories]
    lines.extend(["", "### Broad handlers needing a deliberate fallback decision", ""])
    for item in broad_review:
        lines.append(
            f"- `{item.path}:{item.line}` `{item.owner}` catches `{item.exception_type}` — **{item.category}**. `{item.excerpt}`"
        )
    if not broad_review:
        lines.append("- None detected.")

    lines.extend([
        "",
        "### Specific fallback patterns worth deciding explicitly",
        "",
        "- `backend/knowledge_vectors.py:59` (`_has_vector_ann_index`) catches any exception from LanceDB index inspection and returns `False`. This treats an inspection failure as 'no usable ANN index'; likely correctness-preserving but can trigger slower search or unnecessary index work. Decide whether a warning is needed.",
        "- `backend/chat_attachments.py:620` catches reranker initialization failure and continues with vector ranking. The failure is logged, but ranking quality changes. Decide whether the chat should also show a one-time warning in the attachment result diagnostics.",
        "- `backend/model/metadata.py:12` and `:94` fall back after `.value`/`.tolist()` conversion exceptions (`pass`/`None`). This is robust for varied parser scalar types, but a failed conversion can omit metadata. Verify that missing MTP/model-shape metadata is surfaced as 'unknown' rather than interpreted as definitively absent.",
        "- `backend/model_load_profiles.py` handles missing package-version metadata as `unknown`, then raises if required llama load-mode support is unavailable. This is diagnostic fallback, not silent model-load downgrade.",
        "- `backend/openai_routes.py` has streaming/client-disconnect catches that suppress close errors after the response is already ending. Usually appropriate cleanup; preserve the primary generation error.",
        "- `frontend/static/js/app-state.js` catches localStorage failures and retains in-memory state. This is an intentional persistence degradation when browser storage is blocked/full; users may lose non-server-persisted UI preferences/logs after reload.",
        "- `frontend/static/js/app-chat.js` and `app-library.js` use JSON parse fallbacks for error bodies. This avoids hiding HTTP errors when the server returns non-JSON, but can reduce error detail to a generic message.",
        "",
        "## Frontend JavaScript catch clauses",
        "",
        f"- JavaScript catch clauses: **{len(js_catches)}**.",
        f"- Catches classified as empty/suppressed, default-returning or inspect-needed: **{len(js_review)}**.",
        "- A complete catch inventory (source location, variable-use flag, category and excerpt) is included in the CSV inventory.",
        "",
    ])
    for item in js_review:
        lines.append(
            f"- `{item['path']}:{item['line']}` — **{item['category']}**; catch variable `{item['variable']}` used: `{item['variable_used']}`. `{item['excerpt']}`"
        )

    lines.extend([
        "",
        "## Potentially unused code",
        "",
        f"- Unreferenced private top-level backend functions/classes: **{len(unused_private)}**.",
        f"- Local unused-import candidates outside known compatibility façades: **{len(unused_imports)}**.",
        f"- Frontend function declarations with no other textual reference: **{len(unused_frontend)}**.",
        "- Scans are conservative. Package/module façades (`backend/server.py`, `backend/knowledge.py`, `backend/knowledge_common.py`, `backend/model/gguf_inspector.py`, package `__init__.py`) intentionally re-export names and are excluded from local import checks.",
    ])
    for item in unused_private:
        lines.append(f"- `{item['path']}:{item['line']}` — `{item['name']}` ({item['kind']}).")
    for item in unused_imports:
        lines.append(f"- `{item['path']}:{item['line']}` — `{item['name']}` imported from `{item['imported']}` but not referenced locally.")
    for item in unused_frontend:
        lines.append(f"- `{item['path']}:{item['line']}` — frontend function `{item['name']}` has no other textual reference.")
    if not unused_private and not unused_imports and not unused_frontend:
        lines.append("- No candidates found by these conservative checks.")

    lines.extend([
        "",
        "## User-misuse and boundary checks",
        "",
        "- Request schemas constrain paths/string sizes, list sizes, model paths, Top-K ranges, parser option ranges, attachment modes and operation types.",
        "- GUI ingestion settings clamp overlap below chunk size; `KnowledgeIngestRequest` now enforces the same relationship before a job can be queued (HTTP 422 on invalid input).",
        "- Retrieval settings normalize Embedder Top K to be at least Reranker Top K; the UI also commits both fields together and validates whole numbers in 1–1000.",
        "- Chat attachment IDs reject path traversal; unsupported/empty uploads and context-overflow pending attachments are covered by tests.",
        "- Destructive library/embedder maintenance requires explicit confirmation tokens; session delete/move/copy paths have nested-tree and attachment-cleanup coverage.",
        "- Remaining valuable user-misuse scenarios: files disappear/change between selection and import; mixed valid/invalid batch paths; invalid topic/library IDs in stale tabs; selecting an embedder that is removed during queued retrieval; rapid Stop/Unload while a job changes phase; closing/reloading during long operations; deleting/moving nested chats with pinned attachments and saved plagiarism findings.",
        "",
        "## Test gaps and next priorities",
        "",
        "1. Add Playwright or equivalent browser automation for end-to-end journeys: first start, load/stop/unload, import/parse/embed, RAG/plagiarism, attachment pin/remove/delete, and history reload/transfer.",
        "2. Convert critical shared frontend globals into an explicit dependency contract with a runtime timing check; the current static dependency report is heuristic.",
        "3. Maintain a reviewed fallback register. New broad catches and silent defaults should trigger review; do not make safe cleanup handlers noisy by default.",
        "4. Add a real `ruff`/`pyflakes` CI job when a linter dependency can be installed; this environment has no such tool installed. Preserve compatibility re-exports.",
        "5. Run native Windows Tkinter packaging and CUDA/llama.cpp validation on the target Windows machine; CPU-only CI cannot validate those paths.",
        "",
        "## Limitations",
        "",
        "- Static text/AST scanning cannot prove a fallback is reached, whether code is dead behind dynamic dispatch, or whether every DOM interaction works in a real browser.",
        "- The test inventory count is collected runtime cases at audit time; it changes when parametrized tests or optional dependency conditions change.",
        "- Windows installer/packaging, native CUDA/llama.cpp inference, Tkinter dialogs, OS file pickers, and the installed `llama-cpp-python` build require target-machine validation.",
        "",
    ])
    return "\n".join(lines)


def write_fallback_inventory(root: Path, output: Path) -> None:
    """Write the complete Python and frontend JS catch inventory as CSV."""
    import csv

    rows: list[dict[str, object]] = []
    for finding in collect_python_exception_findings(root, broad_only=False):
        rows.append({
            "layer": finding.layer,
            "path": finding.path,
            "line": finding.line,
            "owner": finding.owner,
            "exception_type": finding.exception_type,
            "category": finding.category,
            "catch_variable": "",
            "catch_variable_used": "",
            "excerpt": finding.excerpt,
        })
    for finding in collect_javascript_catches(root):
        rows.append({
            "layer": "frontend JavaScript",
            "path": finding["path"],
            "line": finding["line"],
            "owner": "",
            "exception_type": "catch",
            "category": finding["category"],
            "catch_variable": finding["variable"],
            "catch_variable_used": finding["variable_used"],
            "excerpt": finding["excerpt"],
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "layer", "path", "line", "owner", "exception_type", "category",
            "catch_variable", "catch_variable_used", "excerpt",
        ])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda item: (str(item["layer"]), str(item["path"]), int(item["line"]))))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fallback-csv", type=Path, default=None)
    args = parser.parse_args()
    report = build_audit_report(args.root)
    if args.output is None:
        print(report)
    else:
        args.output.write_text(report, encoding="utf-8")
        print(f"Wrote audit report: {args.output}")
    if args.fallback_csv is not None:
        write_fallback_inventory(args.root, args.fallback_csv)
        print(f"Wrote fallback inventory: {args.fallback_csv}")


if __name__ == "__main__":
    main()
