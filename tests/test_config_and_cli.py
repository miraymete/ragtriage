import json
import textwrap

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from ragtriage.cli import app
from ragtriage.config import (
    AnthropicSpec,
    FixedChunker,
    RecursiveChunker,
    SentenceChunker,
    SentenceTransformerSpec,
    VectorSpec,
    load_config,
)
from ragtriage.runner import run_experiments

runner = CliRunner()

EXPERIMENT = """
  - name: {name}
    chunker: {{type: fixed, size: 50}}
    retriever: {{type: bm25}}
"""


@pytest.fixture
def workspace(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Ankara başkenttir. " * 3 + "İzmir bir liman kentidir.", "utf-8")
    (tmp_path / "qa.jsonl").write_text(
        '{"id": "q1", "question": "İzmir nasıl bir kent?", '
        '"evidence": [{"doc_id": "a", "quote": "İzmir bir liman kentidir."}]}\n'
        '{"id": "q2", "question": "Efes nerede?"}\n',
        "utf-8",
    )
    return tmp_path


def write_config(directory, body=None):
    path = directory / "config.yaml"
    default = "documents: docs\ndataset: qa.jsonl\nk: 1\ndepth: 5\nexperiments:" + (
        EXPERIMENT.format(name="one")
    )
    path.write_text(textwrap.dedent(body) if body else default, "utf-8")
    return path


def test_load_config_builds_typed_specs_and_resolves_paths_from_the_file(workspace):
    path = write_config(
        workspace,
        """\
        documents: docs
        dataset: qa.jsonl
        experiments:
          - name: f
            chunker: {type: fixed, size: 10}
            retriever: {type: bm25}
          - name: r
            chunker: {type: recursive, size: 10, overlap: 2}
            retriever: {type: bm25, tokenizer: naive}
          - name: s
            chunker: {type: sentence, max_chars: 10}
            retriever: {type: vector, embedder: {type: hashing, dim: 8}}
        """,
    )
    config = load_config(path)
    assert config.documents == workspace / "docs"
    assert config.dataset == workspace / "qa.jsonl"
    f, r, s = config.experiments
    assert isinstance(f.chunker, FixedChunker)
    assert isinstance(r.chunker, RecursiveChunker)
    assert isinstance(s.chunker, SentenceChunker)
    assert isinstance(s.retriever, VectorSpec)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("chunker: {type: fixed, size: 10, overlp: 2}", "overlp"),
        ("chunker: {type: fixed, size: 10, overlap: 10}", "overlap"),
        ("chunker: {type: magic, size: 10}", "magic"),
        ("chunker: {type: recursive, size: 0}", "size"),
    ],
)
def test_bad_chunker_settings_fail_at_load(workspace, change, message):
    path = write_config(
        workspace,
        f"""\
        documents: docs
        dataset: qa.jsonl
        experiments:
          - name: x
            {change}
            retriever: {{type: bm25}}
        """,
    )
    with pytest.raises(ValidationError, match=message):
        load_config(path)


def test_depth_must_exceed_k(workspace):
    path = write_config(
        workspace,
        "documents: docs\ndataset: qa.jsonl\nk: 5\ndepth: 5\nexperiments:"
        + EXPERIMENT.format(name="one"),
    )
    with pytest.raises(ValidationError, match="must exceed k"):
        load_config(path)


@pytest.mark.parametrize("model", ["   ", "\t"])
def test_model_names_cannot_be_whitespace_only(model):
    with pytest.raises(ValidationError, match="model must not be blank"):
        SentenceTransformerSpec(type="sentence_transformers", model=model)
    with pytest.raises(ValidationError, match="model must not be blank"):
        AnthropicSpec(provider="anthropic", model=model)


def test_sentence_transformer_model_name_cannot_be_empty():
    with pytest.raises(ValidationError, match="model"):
        SentenceTransformerSpec(type="sentence_transformers", model="")


def test_experiment_names_must_be_unique(workspace):
    path = write_config(
        workspace,
        "documents: docs\ndataset: qa.jsonl\nexperiments:"
        + EXPERIMENT.format(name="same")
        + EXPERIMENT.format(name="same"),
    )
    with pytest.raises(ValidationError, match="duplicate"):
        load_config(path)


@pytest.mark.parametrize("body", ["- a\n- b\n", "just text\n"])
def test_top_level_must_be_a_mapping(workspace, body):
    with pytest.raises(ValueError, match="mapping"):
        load_config(write_config(workspace, body))


def test_run_experiments_scores_and_reuses_one_embedder(workspace, monkeypatch):
    built = []

    from ragtriage import runner as runner_module
    from ragtriage.pipelines.embeddings import HashingEmbedder

    def counting(spec):
        built.append(spec)
        return HashingEmbedder(spec.dim)

    monkeypatch.setattr(runner_module, "build_embedder", counting)
    path = write_config(
        workspace,
        """\
        documents: docs
        dataset: qa.jsonl
        k: 1
        depth: 5
        experiments:
          - name: a
            chunker: {type: sentence, max_chars: 40}
            retriever: {type: vector, embedder: {type: hashing, dim: 512}}
          - name: b
            chunker: {type: fixed, size: 40}
            retriever: {type: vector, embedder: {type: hashing, dim: 512}}
          - name: c
            chunker: {type: sentence, max_chars: 40}
            retriever: {type: bm25, tokenizer: turkish_prefix}
        """,
    )
    a, b, c = run_experiments(load_config(path))
    assert len(built) == 1
    assert (a.name, b.name, c.name) == ("a", "b", "c")
    assert a.report.mean["recall@1"] == 1.0
    assert c.report.mean["recall@1"] == 1.0
    assert a.report.n_unanswerable_skipped == 1
    assert a.context_chars > 0
    assert a.retrieval_ms > 0


def test_cli_prints_table_and_writes_json(workspace):
    out = workspace / "results.json"
    result = runner.invoke(
        app, ["run", str(write_config(workspace)), "--out", str(out), "--failures"]
    )
    assert result.exit_code == 0, result.output
    assert "| Experiment | Chunks | Recall@1 |" in result.output
    assert "| one |" in result.output
    assert "one: 0 failed" in result.output
    assert "Scored 1 questions. Skipped 1 unanswerable." in result.output
    [saved] = json.loads(out.read_text("utf-8"))
    assert saved["name"] == "one"
    assert saved["report"]["mean"]["recall@1"] == 1.0
    assert saved["report"]["per_example"][0]["example_id"] == "q1"


def test_cli_creates_missing_folders_for_its_outputs(workspace):
    # A fresh clone has no results/ folder. The run must not finish and then fail to save.
    out = workspace / "results" / "nested" / "results.json"
    html = workspace / "reports" / "nested" / "report.html"
    args = ["run", str(write_config(workspace)), "--out", str(out), "--html", str(html)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text("utf-8"))[0]["name"] == "one"
    assert html.read_text("utf-8").startswith("<!doctype html>")


def test_cli_rejects_the_same_path_for_out_and_html_before_running(workspace):
    # Otherwise the HTML silently replaces the JSON (or the reverse) and both say "Wrote".
    target = workspace / "results.json"
    args = ["run", str(write_config(workspace)), "--out", str(target), "--html", str(target)]
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "--out and --html both point to" in result.output
    assert "Scored" not in result.output
    assert not target.exists()


@pytest.mark.parametrize("flag", ["--out", "--html"])
def test_cli_rejects_an_output_path_that_is_a_folder_before_running(workspace, flag):
    # Otherwise the run finishes (and may pay for generation) and then dies with a traceback.
    folder = workspace / "results"
    folder.mkdir()
    result = runner.invoke(app, ["run", str(write_config(workspace)), flag, str(folder)])
    assert result.exit_code == 2
    assert f"error: {flag}" in result.output
    assert "is a folder" in result.output
    assert "Traceback" not in result.output
    assert "Scored" not in result.output


@pytest.mark.parametrize("flag", ["--out", "--html"])
def test_cli_rejects_an_output_path_under_a_file_before_running(workspace, flag):
    # mkdir cannot create a folder inside a file, which would otherwise fail after the run.
    config = write_config(workspace)
    result = runner.invoke(app, ["run", str(config), flag, str(config / "nested" / "out.json")])
    assert result.exit_code == 2
    assert f"error: {flag}" in result.output
    assert "is a file, not a folder" in result.output
    assert "Traceback" not in result.output
    assert "Scored" not in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--confidence", "2"], "--confidence must be between 0 and 1"),
        (["--confidence", "0"], "--confidence must be between 0 and 1"),
        (["--resamples", "0"], "--resamples must be at least 1"),
        (["--permutations", "0"], "--permutations must be at least 1"),
        (["--seed", "-1"], "--seed must be 0 or greater"),
    ],
)
def test_cli_names_the_flag_for_a_bad_statistics_value(workspace, args, message):
    # Without this the user saw "1 validation error for BootstrapSettings / n_resamples ...".
    result = runner.invoke(app, ["run", str(write_config(workspace)), "--stats", *args])
    assert result.exit_code == 2
    assert f"error: {message}" in result.output
    assert "validation error" not in result.output


@pytest.mark.parametrize(
    "args",
    [["--confidence", "0.9"], ["--resamples", "50", "--seed", "3"], ["--permutations", "10"]],
)
def test_cli_rejects_statistics_settings_when_no_statistics_are_requested(workspace, args):
    # Otherwise the setting is accepted and silently changes nothing.
    result = runner.invoke(app, ["run", str(write_config(workspace)), *args])
    assert result.exit_code == 2
    assert f"error: {', '.join(a for a in args if a.startswith('--'))} only apply" in result.output
    assert "Scored" not in result.output


def test_cli_failures_flag_names_the_failed_question(workspace):
    (workspace / "qa.jsonl").write_text(
        '{"id": "q9", "question": "zürafa", '
        '"evidence": [{"doc_id": "a", "quote": "İzmir bir liman kentidir."}]}\n',
        "utf-8",
    )
    result = runner.invoke(app, ["run", str(write_config(workspace)), "--failures"])
    assert result.exit_code == 0, result.output
    assert "- [retrieval] q9" in result.output


@pytest.mark.parametrize(
    "body",
    ["experiments: []\n", "not: [valid\n"],
    ids=["invalid_config", "invalid_yaml"],
)
def test_cli_reports_config_errors_without_a_traceback(workspace, body):
    result = runner.invoke(app, ["run", str(write_config(workspace, body))])
    assert result.exit_code == 2
    assert "error:" in result.output
    assert "Traceback" not in result.output


def test_cli_reports_a_missing_file(workspace):
    result = runner.invoke(app, ["run", str(workspace / "nope.yaml")])
    assert result.exit_code == 2
    assert "error:" in result.output


@pytest.mark.parametrize("cache_path", ['""', "."])
def test_load_config_rejects_a_cache_path_that_is_a_directory(workspace, cache_path):
    path = write_config(
        workspace,
        f"""\
        documents: docs
        dataset: qa.jsonl
        experiments:
          - name: f
            chunker: {{type: fixed, size: 10}}
            retriever: {{type: bm25}}
        generation:
          generator: {{provider: anthropic, model: m}}
          cache: {{path: {cache_path}}}
        """,
    )
    with pytest.raises(ValueError, match=r"cache path .* is a directory"):
        load_config(path)


@pytest.mark.parametrize("name", ['""', '"   "'])
def test_load_config_rejects_a_blank_experiment_name(workspace, name):
    path = write_config(
        workspace,
        f"""\
        documents: docs
        dataset: qa.jsonl
        experiments:
          - name: {name}
            chunker: {{type: fixed, size: 10}}
            retriever: {{type: bm25}}
        """,
    )
    with pytest.raises(ValidationError, match="name must not be blank"):
        load_config(path)


def test_load_config_rejects_a_hashing_dim_too_large_to_allocate(workspace):
    path = write_config(
        workspace,
        """\
        documents: docs
        dataset: qa.jsonl
        experiments:
          - name: a
            chunker: {type: fixed, size: 10}
            retriever: {type: vector, embedder: {type: hashing, dim: 99999999999}}
        """,
    )
    with pytest.raises(ValidationError, match="dim"):
        load_config(path)


@pytest.mark.parametrize(
    "retriever",
    ["{type: bm25, k1: .inf}", "{type: bm25, b: .nan}"],
)
def test_load_config_rejects_non_finite_bm25_numbers(workspace, retriever):
    path = write_config(
        workspace,
        f"""\
        documents: docs
        dataset: qa.jsonl
        experiments:
          - name: a
            chunker: {{type: fixed, size: 10}}
            retriever: {retriever}
        """,
    )
    with pytest.raises(ValidationError, match="finite"):
        load_config(path)


@pytest.mark.parametrize(
    "field",
    ["timeout_s: .inf", "price_per_mtok: {input_per_mtok: .inf, output_per_mtok: 1}"],
)
def test_load_config_rejects_non_finite_generator_numbers(workspace, field):
    path = write_config(
        workspace,
        f"""\
        documents: docs
        dataset: qa.jsonl
        experiments:
          - name: a
            chunker: {{type: fixed, size: 10}}
            retriever: {{type: bm25}}
        generation:
          generator: {{provider: anthropic, model: m, {field}}}
        """,
    )
    with pytest.raises(ValidationError, match="finite"):
        load_config(path)


def test_duplicate_yaml_keys_are_rejected(workspace):
    path = write_config(
        workspace,
        "documents: docs\ndataset: qa.jsonl\nk: 3\nk: 10\nexperiments:"
        + EXPERIMENT.format(name="one"),
    )
    with pytest.raises(yaml.YAMLError, match="duplicate key 'k'"):
        load_config(path)


@pytest.mark.parametrize("value", ["true", "yes"])
def test_load_config_rejects_a_yes_or_no_where_a_number_is_expected(workspace, value):
    # YAML reads `yes` and `true` as booleans, and pydantic would turn them into the number 1.
    path = workspace / "bool.yaml"
    path.write_text(
        f"documents: docs\ndataset: qa.jsonl\nk: {value}\nexperiments:"
        + EXPERIMENT.format(name="one"),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="yes/no value"):
        load_config(path)


def test_load_config_names_the_file_when_it_is_not_utf8(workspace):
    path = workspace / "latin1.yaml"
    path.write_bytes("documents: dökümanlar\n".encode("cp1254"))
    with pytest.raises(ValueError, match=r"latin1\.yaml.*not valid UTF-8"):
        load_config(path)


def test_cli_says_when_the_config_path_is_a_folder(workspace):
    result = runner.invoke(app, ["run", str(workspace)])
    assert result.exit_code == 2
    assert "is a folder" in result.output
    assert "Errno" not in result.output


def test_cli_says_when_the_config_file_does_not_exist(workspace):
    missing = workspace / "nope.yaml"
    result = runner.invoke(app, ["run", str(missing)])
    assert result.exit_code == 2
    assert "config file not found" in result.output
    assert "nope.yaml" in result.output
    assert "Errno" not in result.output


def test_cli_shows_a_bad_config_as_plain_lines_with_the_setting_path(workspace):
    # Without this the user saw "2 validation errors for EvalConfig ... [type=extra_forbidden ...]".
    path = write_config(
        workspace,
        "documents: docs\ndataset: qa.jsonl\nk: 1\ndepth: 5\nexperiments:\n"
        "  - name: x\n"
        "    chunker: {type: fixed, size: 50, ovrlap: 2}\n"
        "    retriever: {type: bm25}\n"
        "  - name: y\n"
        "    chunker: {type: fixed, size: 50, overlap: 50}\n"
        "    retriever: {type: bm25}\n",
    )
    result = runner.invoke(app, ["run", str(path)])
    assert result.exit_code == 2
    assert "'experiments.0.chunker.fixed.ovrlap': unknown key, check the spelling" in result.output
    assert "'experiments.1.chunker.fixed': overlap must be in [0, size)" in result.output
    for noise in ("validation error", "pydantic.dev", "[type=", "at least 1 item"):
        assert noise not in result.output


def test_cli_keeps_the_empty_experiments_message_when_nothing_else_is_wrong(workspace):
    path = write_config(workspace, "documents: docs\ndataset: qa.jsonl\nexperiments: []\n")
    result = runner.invoke(app, ["run", str(path)])
    assert result.exit_code == 2
    assert "'experiments': needs at least 1 entry, add one" in result.output
    assert "pydantic.dev" not in result.output


def test_all_empty_documents_say_so_instead_of_an_empty_chunk_list(workspace):
    (workspace / "docs" / "a.txt").write_text("", "utf-8")
    (workspace / "qa.jsonl").write_text('{"id": "q1", "question": "Efes nerede?"}\n', "utf-8")
    result = runner.invoke(app, ["run", str(write_config(workspace))])
    assert result.exit_code == 2
    assert "experiment 'one' produced no chunks" in result.output
    assert "every document is empty" in result.output
    assert "empty chunk list" not in result.output


def test_cli_says_an_empty_model_name_must_not_be_empty(workspace):
    path = write_config(
        workspace,
        "documents: docs\ndataset: qa.jsonl\nexperiments:"
        + EXPERIMENT.format(name="one")
        + "generation: {generator: {provider: anthropic, model: ''}}\n",
    )
    result = runner.invoke(app, ["run", str(path)])
    assert result.exit_code == 2
    assert "'generation.generator.model': must not be empty" in result.output
    assert "String should have" not in result.output
