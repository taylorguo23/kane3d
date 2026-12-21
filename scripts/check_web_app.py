#!/usr/bin/env python3
"""Static, dependency-free validation for the Kane3D Studio HTML app."""

import argparse
from html.parser import HTMLParser
import os
from pathlib import Path
import re
import sys


VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
}


class _StudioHTMLParser(HTMLParser):
    """Collect document structure and inline JavaScript without executing it."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, int]] = []
        self.errors: list[str] = []
        self.ids: list[tuple[str, int]] = []
        self.tags: set[str] = set()
        self.styles: list[str] = []
        self.titles: list[str] = []
        self.inline_scripts: list[tuple[str, int]] = []
        self.doctype = ""
        self.meta_charsets: list[str] = []
        self._style_parts: list[str] = []
        self._title_parts: list[str] = []
        self._script_parts: list[str] | None = None
        self._script_start = 0
        self._script_is_inline = False

    def handle_decl(self, decl: str) -> None:
        self.doctype = decl

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        self.tags.add(tag)
        line = self.getpos()[0]
        attr_map = {name.lower(): value for name, value in attrs}
        if "id" in attr_map:
            self.ids.append((attr_map["id"] or "", line))
        if tag == "meta" and "charset" in attr_map:
            self.meta_charsets.append((attr_map["charset"] or "").strip())
        if tag == "style":
            self._style_parts = []
        elif tag == "title":
            self._title_parts = []
        elif tag == "script":
            self._script_parts = []
            self._script_start = line
            self._script_is_inline = not bool(attr_map.get("src"))
        if tag not in VOID_TAGS:
            self.stack.append((tag, line))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag not in VOID_TAGS:
            self.errors.append(
                f"line {self.getpos()[0]}: non-void element <{tag}/> cannot be self-closing in HTML5"
            )
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        line = self.getpos()[0]
        if tag == "style" and self._style_parts:
            self.styles.append("".join(self._style_parts))
            self._style_parts = []
        elif tag == "title" and self._title_parts:
            self.titles.append("".join(self._title_parts))
            self._title_parts = []
        elif tag == "script" and self._script_parts is not None:
            if self._script_is_inline:
                self.inline_scripts.append(("".join(self._script_parts), self._script_start))
            self._script_parts = None
            self._script_is_inline = False
        if tag in VOID_TAGS:
            return
        if not self.stack:
            self.errors.append(f"line {line}: unexpected closing tag </{tag}>")
            return
        open_tag, open_line = self.stack[-1]
        if open_tag != tag:
            self.errors.append(
                f"line {line}: mismatched closing tag </{tag}>; "
                f"expected </{open_tag}> opened on line {open_line}"
            )
            # Recover at the nearest matching ancestor, if one exists.
            match = next(
                (index for index in range(len(self.stack) - 1, -1, -1)
                 if self.stack[index][0] == tag),
                None,
            )
            if match is None:
                return
            for unclosed_tag, unclosed_line in self.stack[match + 1:]:
                self.errors.append(f"line {unclosed_line}: unclosed tag <{unclosed_tag}>")
            del self.stack[match:]
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._script_parts is not None:
            self._script_parts.append(data)
        elif self.stack and self.stack[-1][0] == "style":
            self._style_parts.append(data)
        elif self.stack and self.stack[-1][0] == "title":
            self._title_parts.append(data)

    def finish(self) -> None:
        for tag, line in self.stack:
            self.errors.append(f"line {line}: unclosed tag <{tag}>")
        if self._script_is_inline and self._script_parts is not None:
            self.inline_scripts.append(("".join(self._script_parts), self._script_start))

    def close(self) -> None:
        super().close()
        # HTMLParser calls the active element's data before EOF. Script data is
        # already complete here, so capture only once.
        if self._script_parts is not None and self._script_is_inline:
            source = "".join(self._script_parts)
            self.inline_scripts.append((source, self._script_start))
            self._script_parts = None


class _JSScanner:
    """Small JS lexer used to validate delimiters and locate real code tokens."""

    _EXPRESSION_WORDS = {
        "return", "throw", "case", "delete", "void", "typeof", "instanceof",
        "in", "of", "yield", "await", "else", "do", "new",
    }

    def __init__(self, source: str, label: str) -> None:
        self.source = source
        self.label = label
        self.errors: list[str] = []
        self.braces: list[tuple[int, str]] = []
        self.strings: list[tuple[int, int, str]] = []
        self.ignored: list[tuple[int, int]] = []
        self.comments: list[tuple[int, int]] = []

    def error(self, index: int, message: str) -> None:
        line = self.source.count("\n", 0, index) + 1
        self.errors.append(f"{self.label}, line {line}: {message}")

    def scan(self) -> None:
        end = self._region(0, interpolation=False)
        if end != len(self.source):
            self.error(end, "unexpected trailing JavaScript")

    def _region(self, start: int, interpolation: bool) -> int:
        text = self.source
        size = len(text)
        index = start
        delimiters: list[tuple[str, int]] = []
        regex_allowed = True
        while index < size:
            char = text[index]
            if char.isspace():
                index += 1
                continue
            if text.startswith("//", index):
                end = text.find("\n", index + 2)
                end = size if end < 0 else end
                self.ignored.append((index, end))
                self.comments.append((index, end))
                index = end
                continue
            if text.startswith("/*", index):
                end = text.find("*/", index + 2)
                if end < 0:
                    self.ignored.append((index, size))
                    self.comments.append((index, size))
                    self.error(index, "unclosed block comment")
                    return size
                end += 2
                self.ignored.append((index, end))
                self.comments.append((index, end))
                index = end
                continue
            if char in "'\"":
                end = self._quoted(index, char)
                regex_allowed = False
                index = end
                continue
            if char == "`":
                index = self._template(index)
                regex_allowed = False
                continue
            if char == "/" and regex_allowed:
                index = self._regex(index)
                regex_allowed = False
                continue
            if char in "([{":
                delimiters.append((char, index))
                if char == "{":
                    self.braces.append((index, "{"))
                regex_allowed = True
                index += 1
                continue
            if char in ")]}":
                if char == "}" and interpolation and not delimiters:
                    self.braces.append((index, "}"))
                    return index + 1
                if not delimiters:
                    self.error(index, f"unmatched closing delimiter {char!r}")
                    index += 1
                    regex_allowed = False
                    continue
                opener, _ = delimiters[-1]
                expected = {"(": ")", "[": "]", "{": "}"}[opener]
                if char == "}":
                    self.braces.append((index, "}"))
                if char != expected:
                    self.error(index, f"mismatched delimiter {char!r}; expected {expected!r}")
                delimiters.pop()
                regex_allowed = False
                index += 1
                continue
            if char.isalpha() or char in "_$":
                end = index + 1
                while end < size and (text[end].isalnum() or text[end] in "_$"):
                    end += 1
                regex_allowed = text[index:end].lower() in self._EXPRESSION_WORDS
                index = end
                continue
            if char.isdigit() or (char == "." and index + 1 < size and text[index + 1].isdigit()):
                index += 1
                while index < size and (text[index].isalnum() or text[index] in "._"):
                    index += 1
                regex_allowed = False
                continue
            if char in ",;:?=!&|+-*%^~<>":
                if text.startswith(("++", "--"), index):
                    # Postfix increment/decrement completes an expression; a
                    # following slash is division, never a regex delimiter.
                    index += 2
                    regex_allowed = False
                    continue
                regex_allowed = True
            else:
                regex_allowed = False
            index += 1
        for opener, position in delimiters:
            self.error(position, f"unclosed delimiter {opener!r}")
        if interpolation:
            self.error(start, "unclosed template interpolation")
        return index

    def _quoted(self, start: int, quote: str) -> int:
        text = self.source
        index = start + 1
        while index < len(text):
            if text[index] == "\\":
                index += 2
                continue
            if text[index] == quote:
                end = index + 1
                self.strings.append((start, end, text[start + 1:index]))
                self.ignored.append((start, end))
                return end
            if text[index] in "\r\n":
                self.error(index, "unclosed string literal")
                return index + 1
            index += 1
        self.error(start, "unclosed string literal")
        return len(text)

    def _regex(self, start: int) -> int:
        text = self.source
        index = start + 1
        in_class = False
        while index < len(text):
            char = text[index]
            if char == "\\":
                index += 2
                continue
            if char in "\r\n":
                self.error(start, "unclosed regular expression literal")
                return index + 1
            if char == "[":
                in_class = True
            elif char == "]":
                in_class = False
            elif char == "/" and not in_class:
                index += 1
                while index < len(text) and (text[index].isalpha() or text[index] == "_"):
                    index += 1
                self.ignored.append((start, index))
                return index
            index += 1
        self.error(start, "unclosed regular expression literal")
        return len(text)

    def _template(self, start: int) -> int:
        text = self.source
        index = start + 1
        while index < len(text):
            if text[index] == "\\":
                index += 2
                continue
            if text[index] == "`":
                self.ignored.append((start, index + 1))
                return index + 1
            if text.startswith("${", index):
                self.ignored.append((start, index))
                index = self._region(index + 2, interpolation=True)
                start = index
                continue
            index += 1
        self.error(start, "unclosed template literal")
        self.ignored.append((start, len(text)))
        return len(text)

    def code_without_comments(self) -> str:
        """Mask JavaScript comments while preserving offsets and newlines."""
        characters = list(self.source)
        for start, end in self.comments:
            for index in range(start, end):
                if characters[index] not in "\r\n":
                    characters[index] = " "
        return "".join(characters)

    def is_ignored(self, index: int) -> bool:
        return any(start <= index < end for start, end in self.ignored)


def _script_id_errors(
    source: str, line: int, ids: set[str], scanner: _JSScanner | None = None
) -> list[str]:
    errors: list[str] = []
    patterns = (
        ("getElementById", re.compile(r"getElementById\s*\(\s*(['\"])(.*?)\1\s*\)", re.DOTALL)),
        ("byId", re.compile(r"\bbyId\s*\(\s*(['\"])(.*?)\1\s*\)", re.DOTALL)),
        ("querySelector", re.compile(r"querySelector\s*\(\s*(['\"])#(.*?)\1\s*\)", re.DOTALL)),
    )
    for method, pattern in patterns:
        for match in pattern.finditer(source):
            if scanner is not None and scanner.is_ignored(match.start()):
                continue
            value = match.group(2)
            offset_line = line + source.count("\n", 0, match.start())
            if value not in ids:
                errors.append(
                    f"script starting on line {line}, line {offset_line}: "
                    f"{method} references missing DOM id {value!r}"
                )
    return errors


def _named_function_span(
    source: str, scanner: _JSScanner, name: str
) -> tuple[int, int] | None:
    match = re.search(
        rf"\bfunction\s+{re.escape(name)}\s*\([^)]*\)\s*\{{", source, re.IGNORECASE
    )
    if match is None or scanner.is_ignored(match.start()):
        return None
    opening = match.end() - 1
    depth = 0
    for position, token in scanner.braces:
        if position < opening:
            continue
        if token == "{":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return opening, position
    return None


def _check_studio_contract(
    source: str, scripts: list[tuple[str, int]], errors: list[str], warnings: list[str],
    document_source: str | None = None,
) -> None:
    for required in (
        "./api/hardware", "./api/evaluate", "window.location.protocol",
        "scheduleRender", "document.hidden", "visibilitychange", "panel-studio",
        ".xyz", "POSCAR", ".json",
    ):
        if required not in source:
            errors.append(f"missing Studio v1.0.0 contract token {required!r}")
    if not re.search(r"parse|split|JSON\.parse|FileReader|readAsText|includes", source):
        errors.append("missing structure-file parsing logic for .xyz, POSCAR, or .json")

    if not re.search(r"\bfunction\s+scheduleRender\s*\(", source):
        errors.append("missing scheduleRender function")
    scanners = [_JSScanner(script, f"script starting on line {line}")
                for script, line in scripts]
    raf_positions: list[tuple[int, int, _JSScanner]] = []
    for scanner in scanners:
        scanner.scan()
        for match in re.finditer(r"\brequestAnimationFrame\s*\(", scanner.source):
            if not scanner.is_ignored(match.start()):
                raf_positions.append((match.start(), 0, scanner))
    # Position and scanner pairs are kept together so each call site can be
    # checked against the body that actually contains it.
    calls: list[tuple[int, _JSScanner]] = [(position, scanner) for position, _, scanner in raf_positions]
    if len(calls) > 1:
        errors.append(f"found {len(calls)} requestAnimationFrame call sites; expected at most 1")
    for position, scanner in calls:
        span = _named_function_span(scanner.source, scanner, "scheduleRender")
        if span is None or not (span[0] < position < span[1]):
            errors.append("requestAnimationFrame call site is outside scheduleRender")
            break

    for sample in ("166", "HgTe", "CdSe/ZnS", "CsPbBr3"):
        if sample not in source:
            errors.append(f"missing built-in sample token {sample!r}")
    if "conf_d0_nm" not in source:
        errors.append("missing conf_d0_nm field")
    if not re.search(
        r"conf_d0_nm\s*[:=]\s*['\"]?1\.35\b|"
        r"\b1\.35\b[^;\n]{0,60}\bconf_d0_nm\b",
        source,
        re.IGNORECASE,
    ):
        errors.append("conf_d0_nm is not associated with the expected value 1.35")
    yaml_span = None
    for scanner in scanners:
        span = _named_function_span(scanner.source, scanner, "buildYamlSpec")
        if span is not None:
            yaml_span = (scanner, span)
            break
    fixed_calls = [
        (scanner, match.start())
        for scanner in scanners
        for match in re.finditer(r"\.toFixed\s*\(\s*4\s*\)", scanner.source)
        if not scanner.is_ignored(match.start())
    ]
    if yaml_span is None or not any(
        scanner is yaml_span[0] and yaml_span[1][0] < position < yaml_span[1][1]
        for scanner, position in fixed_calls
    ):
        errors.append("buildYamlSpec must call .toFixed(4) inside its function body")
    for field in ("neck_mode", "compute_device"):
        if field not in source:
            errors.append(f"missing Studio field {field!r}")

    synthetic_81 = re.search(
        r"(?:length\s*:\s*81\b|Array\s*\(\s*81\s*\)|range\s*\(\s*81\s*\)|"
        r"(?:<|<=)\s*81\b|\b81\s*(?:atoms?|points?)|"
        r"(?:synthetic|fallback)[^;\n]{0,120}\b81\b)",
        source,
        re.IGNORECASE,
    )
    if synthetic_81:
        errors.append("found prohibited 81-atom synthetic grid fallback")

    legacy_spacing = re.search(
        r"conf_d0_nm\s*[:=]\s*['\"]?1\.45\b|"
        r"\b1\.45\b[^;\n]{0,60}\bconf_d0_nm\b",
        source,
        re.IGNORECASE,
    )
    if legacy_spacing:
        warnings.append("conf_d0_nm is associated with legacy value 1.45; expected 1.35")

    embargo_patterns = [
        r"\b#?G[1-9]\d?[A-D]\b",
        r"\b202[5-9]\s*[-–—]\s*P\s*\d+\b",
        r"\b202[5-9]\s*[-–— ]+\s*NSFC\b",
        r"\bMF[-_ ]?\d{2}\b",
    ]
    denylist_path = Path(os.environ.get(
        "P13_EMBARGO_DENYLIST",
        str(Path(__file__).resolve().parents[1] / ".internal" / "embargo_denylist.txt"),
    )).expanduser()
    if denylist_path.is_file():
        embargo_patterns.extend(
            re.escape(line.strip())
            for line in denylist_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    for pattern in embargo_patterns:
        for scan_source in (source, document_source or source):
            match = re.search(pattern, scan_source, re.IGNORECASE)
            if match:
                line = scan_source.count("\n", 0, match.start()) + 1
                errors.append(f"line {line}: prohibited project reference detected")
                break


def check_web_app(html_path: str | Path) -> tuple[list[str], list[str]]:
    """Return static validation errors and warnings for a Studio HTML file."""
    path = Path(html_path)
    if not path.is_file():
        return [f"file does not exist: {path}"], []
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [f"cannot read {path}: {exc}"], []
    if not raw:
        return [f"file is empty: {path}"], []
    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"file is not valid UTF-8: {exc}"], []

    errors: list[str] = []
    warnings: list[str] = []
    parser = _StudioHTMLParser()
    try:
        parser.feed(source)
        parser.close()
        parser.finish()
    except Exception as exc:  # HTMLParser can raise on malformed declarations.
        errors.append(f"HTML parser failed: {exc}")
    errors.extend(parser.errors)

    if not re.match(r"\s*doctype\s+html(?:\s|>|$)", parser.doctype, re.IGNORECASE):
        errors.append("missing DOCTYPE html declaration")
    for tag in ("html", "head", "body"):
        if tag not in parser.tags:
            errors.append(f"missing <{tag}> element")
    if not any(value.lower().replace(" ", "") == "utf-8" for value in parser.meta_charsets):
        errors.append('missing <meta charset="utf-8"> declaration')
    if not any(title.strip() for title in parser.titles):
        errors.append("missing non-empty <title> element")
    if not any(style.strip() for style in parser.styles):
        errors.append("missing non-empty <style> block")
    if not any(script.strip() for script, _ in parser.inline_scripts):
        errors.append("missing non-empty inline <script> block")

    id_counts: dict[str, int] = {}
    for dom_id, line in parser.ids:
        id_counts[dom_id] = id_counts.get(dom_id, 0) + 1
        if id_counts[dom_id] == 2:
            errors.append(f"line {line}: duplicate DOM id {dom_id!r}")
    known_ids = set(id_counts)
    scanners = [_JSScanner(script, f"script starting on line {line}")
                for script, line in parser.inline_scripts]
    for scanner in scanners:
        scanner.scan()
        errors.extend(scanner.errors)
    for (script, line), scanner in zip(parser.inline_scripts, scanners):
        errors.extend(_script_id_errors(script, line, known_ids, scanner))

    js_source = "\n".join(scanner.code_without_comments() for scanner in scanners)
    _check_studio_contract(js_source, parser.inline_scripts, errors, warnings, source)
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    argument_parser = argparse.ArgumentParser(
        description="Statically validate the Kane3D Studio v1.0.0 HTML app."
    )
    argument_parser.add_argument("html_path", help="path to the Studio HTML file")
    args = argument_parser.parse_args(argv)
    errors, warnings = check_web_app(args.html_path)
    for message in errors:
        print(f"ERROR: {message}")
    for message in warnings:
        print(f"WARNING: {message}")
    if errors or warnings:
        return 1
    print("OK: no issues found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
