import json

import pytest
from pydantic import ValidationError

from ragtriage import Chunk, Document, Evidence, load_documents, load_qa_examples
from ragtriage.datasets import resolve_quote

DOCUMENT = Document(id="d", text="Ankara başkenttir. İzmir bir liman kentidir. Ankara büyüktür.")


@pytest.mark.parametrize(
    "spans", [{"start": 5, "end": 5}, {"start": 9, "end": 5}, {"start": -1, "end": 5}]
)
def test_evidence_rejects_bad_spans(spans):
    with pytest.raises(ValidationError):
        Evidence(doc_id="d", **spans)


def test_chunk_text_must_match_its_span():
    with pytest.raises(ValidationError):
        Chunk(doc_id="d", start=0, end=5, text="abc")


def test_resolve_quote_finds_offsets():
    evidence = resolve_quote(DOCUMENT, "İzmir bir liman kentidir")
    assert DOCUMENT.text[evidence.start : evidence.end] == "İzmir bir liman kentidir"


def test_resolve_quote_rejects_missing_and_ambiguous_text():
    with pytest.raises(ValueError, match="not found"):
        resolve_quote(DOCUMENT, "Bursa")
    with pytest.raises(ValueError, match="more than once"):
        resolve_quote(DOCUMENT, "Ankara")


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def test_load_qa_examples_handles_quotes_spans_and_unanswerable(tmp_path):
    path = tmp_path / "qa.jsonl"
    write_jsonl(
        path,
        [
            {"id": "a", "question": "?", "evidence": [{"doc_id": "d", "quote": "İzmir"}]},
            {"id": "b", "question": "?", "evidence": [{"doc_id": "d", "start": 0, "end": 6}]},
            {"id": "c", "question": "?"},
        ],
    )
    a, b, c = load_qa_examples(path, {"d": DOCUMENT})
    assert a.evidence[0].start == DOCUMENT.text.index("İzmir")
    assert b.evidence[0].end == 6
    assert not c.answerable


@pytest.mark.parametrize(
    ("evidence", "message"),
    [
        ({"doc_id": "nope", "quote": "x"}, "unknown document"),
        ({"doc_id": "d", "quote": "Bursa"}, "not found"),
        ({"doc_id": "d", "start": 0, "end": 10_000}, "past end"),
    ],
)
def test_load_qa_examples_reports_the_failing_line(tmp_path, evidence, message):
    path = tmp_path / "qa.jsonl"
    write_jsonl(
        path,
        [{"id": "ok", "question": "?"}, {"id": "x", "question": "?", "evidence": [evidence]}],
    )
    with pytest.raises(ValueError, match=rf"qa\.jsonl:2:.*{message}"):
        load_qa_examples(path, {"d": DOCUMENT})


def test_load_documents_keeps_line_endings_so_offsets_stay_true(tmp_path):
    (tmp_path / "a.txt").write_bytes("satır\r\nikinci".encode())
    assert load_documents(tmp_path)["a"].text == "satır\r\nikinci"


def test_load_documents_rejects_empty_directory(tmp_path):
    with pytest.raises(ValueError, match=r"no \.txt files"):
        load_documents(tmp_path)


def test_load_documents_says_when_the_folder_does_not_exist(tmp_path):
    with pytest.raises(ValueError, match="documents folder not found"):
        load_documents(tmp_path / "typo")


def test_load_documents_says_when_the_path_is_a_file(tmp_path):
    file = tmp_path / "a.txt"
    file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a folder"):
        load_documents(file)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("[1]", "expected a JSON object"),
        ('{"id": "q", "question": "?", "evidence": "d"}', "'evidence' must be a list"),
        ('{"id": "q", "question": "?", "evidence": ["d"]}', "evidence must be a mapping"),
        ('{"id": "q", "question": "?", "evidence": [{"quote": "Ankara"}]}', "missing 'doc_id'"),
        (
            '{"id": "q", "question": "?", "evidence": [{"doc_id": ["d"], "quote": "Ankara"}]}',
            "doc_id must be a string",
        ),
        (
            '{"id": "q", "question": "?", "evidence": [{"doc_id": 5, "quote": "Ankara"}]}',
            "doc_id must be a string",
        ),
        (
            '{"id": "q", "question": "?", "evidence": [{"doc_id": "d", "quote": ""}]}',
            "quote must be a non-empty string",
        ),
        (
            '{"id": "q", "question": "?", "evidence": [{"doc_id": "d", "quote": 5}]}',
            "quote must be a non-empty string",
        ),
        (
            '{"id": "q", "question": "?", '
            '"evidence": [{"doc_id": "d", "quote": "Ankara", "grde": 2}]}',
            "unknown key.*grde",
        ),
        (
            '{"id": "q", "question": "?", '
            '"evidence": [{"doc_id": "d", "quote": "Ankara", "start": 0, "end": 3}]}',
            "unknown key.*end.*start|unknown key.*start.*end",
        ),
    ],
)
def test_malformed_test_set_lines_give_a_clear_error(tmp_path, line, message):
    path = tmp_path / "qa.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"qa\.jsonl:1:.*{message}"):
        load_qa_examples(path, {"d": DOCUMENT})


def test_the_same_evidence_span_listed_twice_is_rejected(tmp_path):
    # A quote and offsets that point at the same text would count as two gold items.
    path = tmp_path / "qa.jsonl"
    evidence = [
        {"doc_id": "d", "quote": "İzmir"},
        {
            "doc_id": "d",
            "start": DOCUMENT.text.index("İzmir"),
            "end": 5 + DOCUMENT.text.index("İzmir"),
        },
    ]
    write_jsonl(path, [{"id": "q1", "question": "?", "evidence": evidence}])
    with pytest.raises(ValueError, match=r"qa\.jsonl:1:.*same evidence span.*'d'"):
        load_qa_examples(path, {"d": DOCUMENT})


@pytest.mark.parametrize(
    ("item", "key"),
    [
        ({"doc_id": "d", "quote": "İzmir", "grade": True}, "grade"),
        ({"doc_id": "d", "start": True, "end": 5}, "start"),
        ({"doc_id": "d", "start": 0, "end": True}, "end"),
    ],
)
def test_true_or_false_is_not_accepted_as_a_number_in_evidence(tmp_path, item, key):
    path = tmp_path / "qa.jsonl"
    write_jsonl(path, [{"id": "q1", "question": "?", "evidence": [item]}])
    with pytest.raises(ValueError, match=rf"qa\.jsonl:1:.*{key} must be a whole number"):
        load_qa_examples(path, {"d": DOCUMENT})


@pytest.mark.parametrize(
    ("item", "key"),
    [
        ({"doc_id": "d", "quote": "İzmir", "grade": "2"}, "grade"),
        ({"doc_id": "d", "start": "0", "end": 5}, "start"),
        ({"doc_id": "d", "start": 0, "end": "5"}, "end"),
    ],
)
def test_a_string_is_not_accepted_as_a_number_in_evidence(tmp_path, item, key):
    path = tmp_path / "qa.jsonl"
    write_jsonl(path, [{"id": "q1", "question": "?", "evidence": [item]}])
    with pytest.raises(ValueError, match=rf"qa\.jsonl:1:.*{key} must be a whole number.*string"):
        load_qa_examples(path, {"d": DOCUMENT})


@pytest.mark.parametrize(
    ("item", "missing"),
    [
        ({"doc_id": "d"}, "'start', 'end'"),
        ({"doc_id": "d", "start": 0}, "'end'"),
        ({"doc_id": "d", "end": 5}, "'start'"),
    ],
)
def test_evidence_without_a_quote_or_a_full_span_says_what_is_missing(tmp_path, item, missing):
    path = tmp_path / "qa.jsonl"
    write_jsonl(path, [{"id": "q1", "question": "?", "evidence": [item]}])
    with pytest.raises(
        ValueError,
        match=rf"qa\.jsonl:1:.*needs 'quote', or both 'start' and 'end'; missing {missing}",
    ) as info:
        load_qa_examples(path, {"d": DOCUMENT})
    assert "validation error" not in str(info.value)


def test_duplicate_question_ids_are_rejected_with_both_line_numbers(tmp_path):
    path = tmp_path / "qa.jsonl"
    rows = [{"id": "q1", "question": "a?"}, {"id": "q2", "question": "b?"}]
    rows.append({"id": "q1", "question": "c?"})
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"qa\.jsonl:3:.*duplicate question id 'q1'.*line 1"):
        load_qa_examples(path, {"d": DOCUMENT})


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"id": "", "question": "a?"}, "question id must not be blank"),
        ({"id": "  ", "question": "a?"}, "question id must not be blank"),
        ({"id": "q1", "question": ""}, "question text must not be blank"),
        ({"id": "q1", "question": " \t"}, "question text must not be blank"),
    ],
)
def test_blank_question_id_or_text_is_rejected_with_line_number(tmp_path, row, message):
    path = tmp_path / "qa.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"(?s)qa\.jsonl:1:.*{message}"):
        load_qa_examples(path, {"d": DOCUMENT})


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"id": "q1"}, r"'question': missing, add it"),
        ({"question": "a?"}, r"'id': missing, add it"),
        ({"id": "q1", "question": "a?", "qestion": "x"}, r"'qestion': unknown key"),
        ({"id": 1, "question": "a?"}, r"'id': must be a valid string"),
        ({"id": "q1", "question": "a?", "reference_answer": 5}, r"'reference_answer': must be"),
    ],
)
def test_bad_question_fields_give_one_plain_line_not_a_pydantic_dump(tmp_path, row, message):
    path = tmp_path / "qa.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"qa\.jsonl:1: .*{message}") as info:
        load_qa_examples(path, {"d": DOCUMENT})
    text = str(info.value)
    assert "validation error" not in text
    assert "pydantic" not in text
    assert "\n" not in text


@pytest.mark.parametrize("content", ["", "\n  \n"])
def test_test_set_without_questions_is_rejected(tmp_path, content):
    path = tmp_path / "qa.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=r"qa\.jsonl: .*no questions"):
        load_qa_examples(path, {"d": DOCUMENT})


def test_load_documents_names_the_file_that_is_not_utf8(tmp_path):
    (tmp_path / "good.txt").write_text("İzmir", encoding="utf-8")
    (tmp_path / "bad.txt").write_bytes("İzmir".encode("cp1254") + b"\xff")
    with pytest.raises(ValueError, match=r"bad\.txt.*not valid UTF-8"):
        load_documents(tmp_path)


def test_test_set_says_when_the_file_does_not_exist(tmp_path):
    with pytest.raises(ValueError, match=r"test set not found: .*typo\.jsonl"):
        load_qa_examples(tmp_path / "typo.jsonl", {"d": DOCUMENT})


def test_test_set_says_when_the_path_is_a_folder(tmp_path):
    with pytest.raises(ValueError, match="test set must be a JSONL file, but this is a folder"):
        load_qa_examples(tmp_path, {"d": DOCUMENT})


def test_test_set_says_when_the_file_is_not_utf8(tmp_path):
    path = tmp_path / "qa.jsonl"
    path.write_bytes(b'{"id": "q1", "question": "\xff"}\n')
    with pytest.raises(ValueError, match=r"qa\.jsonl: not valid UTF-8"):
        load_qa_examples(path, {"d": DOCUMENT})


def test_test_set_with_a_utf8_bom_loads(tmp_path):
    # Windows editors often save JSONL with a BOM; json.loads rejects it on the first line.
    path = tmp_path / "qa.jsonl"
    path.write_bytes(b'\xef\xbb\xbf{"id": "q1", "question": "Soru?"}\n')
    examples = load_qa_examples(path, {"d": DOCUMENT})
    assert [e.id for e in examples] == ["q1"]
