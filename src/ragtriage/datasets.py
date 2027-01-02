"""Load documents and test sets from disk."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ragtriage.models import Document, Evidence, QAExample


def load_documents(directory: str | Path) -> dict[str, Document]:
    """Read every .txt file in a directory. The file stem becomes the document id."""
    if Path(directory).is_file():
        # Pointing `documents:` at one file is a common slip; "not found" would be misleading.
        raise ValueError(
            f"documents must be a folder of .txt files, but this is a file: {directory}"
        )
    if not Path(directory).is_dir():
        # A typo in `documents:` should not read as "the folder exists but is empty".
        raise ValueError(f"documents folder not found: {directory}")
    paths = sorted(Path(directory).glob("*.txt"))
    if not paths:
        raise ValueError(f"no .txt files in {directory}")
    documents = {}
    for path in paths:
        # newline="" keeps the bytes as they are: translating line endings would shift every span.
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                text = handle.read()
        except UnicodeDecodeError as error:
            raise ValueError(
                f"{path}: not valid UTF-8 ({error.reason} at byte {error.start})"
            ) from error
        documents[path.stem] = Document(id=path.stem, text=text)
    return documents


def resolve_quote(document: Document, quote: str, grade: int = 1) -> Evidence:
    """Turn a quote into a span. Offsets are error-prone by hand, so test sets cite text instead.

    An ambiguous quote is an error, because guessing could silently label the wrong passage.
    """
    start = document.text.find(quote)
    if start == -1:
        raise ValueError(f"quote not found in {document.id!r}: {quote!r}")
    if document.text.find(quote, start + 1) != -1:
        raise ValueError(f"quote appears more than once in {document.id!r}: {quote!r}")
    return Evidence(doc_id=document.id, start=start, end=start + len(quote), grade=grade)


def _parse_evidence(raw: dict[str, Any], documents: Mapping[str, Document]) -> Evidence:
    if not isinstance(raw, dict):
        raise ValueError(f"evidence must be a mapping, got {type(raw).__name__}")
    doc_id = raw.get("doc_id")
    if doc_id is None:
        raise ValueError("evidence is missing 'doc_id'")
    if not isinstance(doc_id, str):
        # A list or mapping would crash the lookup below with a bare TypeError.
        raise ValueError(f"doc_id must be a string, got {type(doc_id).__name__}: {doc_id!r}")
    if doc_id not in documents:
        raise ValueError(f"unknown document {doc_id!r}")
    for key in ("grade", "start", "end"):
        # Pydantic would read true as 1, silently turning a typo into a real span or grade.
        if isinstance(raw.get(key), bool):
            raise ValueError(f"{key} must be a whole number, not true/false, in {doc_id!r}")
        # Likewise a quoted "12" would be read as 12; a stray string is more likely a slip.
        if isinstance(raw.get(key), str):
            raise ValueError(
                f"{key} must be a whole number, not a string, in {doc_id!r}: {raw[key]!r}"
            )
    if "quote" in raw:
        # Without this, a typo such as `grde` or a leftover `start`/`end` would be dropped silently.
        extra = sorted(set(raw) - {"doc_id", "quote", "grade"})
        if extra:
            raise ValueError(
                f"unknown key(s) {extra} in evidence for {doc_id!r}; "
                "with 'quote' only 'doc_id' and 'grade' are allowed"
            )
        if not isinstance(raw["quote"], str) or not raw["quote"]:
            raise ValueError(f"quote must be a non-empty string in {doc_id!r}: {raw['quote']!r}")
        return resolve_quote(documents[doc_id], raw["quote"], raw.get("grade", 1))
    missing = [key for key in ("start", "end") if key not in raw]
    if missing:
        # Otherwise the user gets a pydantic dump that never mentions 'quote'.
        raise ValueError(
            f"evidence for {doc_id!r} needs 'quote', or both 'start' and 'end'; "
            f"missing {', '.join(repr(key) for key in missing)}"
        )
    evidence = Evidence.model_validate(raw)
    if evidence.end > len(documents[doc_id].text):
        raise ValueError(f"span [{evidence.start}, {evidence.end}) runs past end of {doc_id!r}")
    return evidence


def _lines(path: str | Path, handle: Iterable[str]) -> Iterator[str]:
    """Yield lines, naming the file when its bytes are not UTF-8."""
    try:
        yield from handle
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{path}: not valid UTF-8 ({error.reason}); save the file as UTF-8"
        ) from error


def plain_validation_error(error: ValidationError) -> ValueError:
    """Turn a pydantic error into one plain line, without its type codes and docs link."""
    items = error.errors()
    if any(item["loc"][:1] == ("experiments",) and len(item["loc"]) > 1 for item in items):
        # A bad experiment also makes pydantic report an empty list; that line only adds noise.
        items = [item for item in items if item["type"] != "too_short"]
    parts = []
    for item in items:
        field = ".".join(str(part) for part in item["loc"])
        kind = item["type"]
        if kind == "missing":
            text = "missing, add it"
        elif kind == "extra_forbidden":
            text = "unknown key, check the spelling"
        elif kind == "too_short":
            # pydantic says "Tuple should have at least 1 item after validation, not 0".
            minimum = item.get("ctx", {}).get("min_length", 1)
            text = f"needs at least {minimum} entr{'y' if minimum == 1 else 'ies'}, add one"
        elif kind == "string_too_short":
            # pydantic says "String should have at least 1 character".
            minimum = item.get("ctx", {}).get("min_length", 1)
            text = "must not be empty" if minimum == 1 else f"needs at least {minimum} characters"
        elif kind == "value_error":
            text = str(item["msg"]).removeprefix("Value error, ")
        else:
            text = str(item["msg"]).replace("Input should be", "must be")
        parts.append(f"{field!r}: {text}" if field else text)
    return ValueError("; ".join(parts))


def load_qa_examples(path: str | Path, documents: Mapping[str, Document]) -> list[QAExample]:
    """Read a JSONL test set. Each evidence item has `doc_id` plus `quote` or `start`/`end`."""
    if Path(path).is_dir():
        raise ValueError(f"test set must be a JSONL file, but this is a folder: {path}")
    if not Path(path).exists():
        raise ValueError(f"test set not found: {path}")
    examples: list[QAExample] = []
    seen_ids: dict[str, int] = {}
    # utf-8-sig: Windows editors often add a BOM, which json.loads rejects on the first line.
    # Documents are not treated this way, because stripping a BOM there would shift every span.
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(_lines(path, handle), start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError(f"expected a JSON object, got {type(raw).__name__}")
                evidence = raw.get("evidence", [])
                if not isinstance(evidence, list):
                    raise ValueError(f"'evidence' must be a list, got {type(evidence).__name__}")
                parsed = [_parse_evidence(e, documents) for e in evidence]
                spans = set()
                for item in parsed:
                    # Each item is one gold item, so a repeat would be counted as a second one.
                    span = (item.doc_id, item.start, item.end)
                    if span in spans:
                        raise ValueError(
                            f"the same evidence span [{item.start}, {item.end}) is listed more "
                            f"than once for {item.doc_id!r}"
                        )
                    spans.add(span)
                raw["evidence"] = parsed
                try:
                    example = QAExample.model_validate(raw)
                except ValidationError as invalid:
                    raise plain_validation_error(invalid) from invalid
                if example.id in seen_ids:
                    raise ValueError(
                        f"duplicate question id {example.id!r} (first used on line "
                        f"{seen_ids[example.id]})"
                    )
                seen_ids[example.id] = line_number
                examples.append(example)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not examples:
        raise ValueError(f"{path}: the test set has no questions (empty file or only blank lines)")
    return examples
