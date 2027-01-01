# Troubleshooting

Common problems when running ragtriage, and what to do about them. Errors from `ragtriage run`
start with `error:` and exit with code 2.

## A file is not found

```text
error: config file not found: 'examples/turkish_quickstart/config.yaml' (relative to the current folder)
```

If the config path is a folder, the error says so (`config path '...' is a folder; give the YAML
file itself`): pass the `.yaml` file, not its folder.

Paths are resolved in two different places:

| Path | Relative to |
|---|---|
| The config file given to `ragtriage run` | The folder you run the command from |
| `--out` and `--html` | The folder you run the command from |
| `documents` and `dataset` inside the config | The config file's own folder |

Run the examples from the repository root, or pass an absolute path to the config. Moving a config
file to another folder breaks its relative `documents` and `dataset` paths, so update them or keep
the file where it is.

## Setting up on Windows PowerShell

Create the virtual environment and install from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\ragtriage run examples\turkish_quickstart\config.yaml --failures
```

Calling `.venv\Scripts\...` directly works without activating the environment. If you prefer to
activate it, run `.venv\Scripts\Activate.ps1`; when PowerShell's execution policy blocks that
script, keep using the direct paths above instead.

On Linux or macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/ragtriage run examples/turkish_quickstart/config.yaml --failures
```

If the `ragtriage` command is not found, the environment is not the one you installed into.
`python -m ragtriage.cli run ...` with that environment's Python runs the same command.

## XQuAD-tr examples need their data first

The configs in `examples/xquad_tr/` read `data/xquad_tr/`, which is not in the repository. Without
it, a run stops with an error such as:

```text
error: documents folder not found: ...\examples\xquad_tr\..\..\data\xquad_tr\dev\docs
```

Build the data once from the repository root. It downloads about 712 KB and checks its SHA-256:

```bash
python examples/xquad_tr/prepare.py
```

The script stops if the hash or the recorded split does not match. Source, license and the full
list of commands are in [`examples/xquad_tr/SOURCE.md`](../examples/xquad_tr/SOURCE.md).

## An optional dependency is missing

Embedding models and the Anthropic provider are optional extras, so a plain install does not
include them. A config that needs one stops before any work with one of these messages:

```text
error: this embedder needs: pip install "ragtriage[embeddings]"
error: generation not started: the anthropic provider needs: pip install "ragtriage[anthropic]"
```

In a clone of this repository, install the extra in editable mode:

```bash
pip install -e ".[embeddings]"
pip install -e ".[anthropic]"
```

On Windows, use `.venv\Scripts\python -m pip install -e ".[embeddings]"` as above. Before you
run:

- The first run with a `sentence_transformers` embedder downloads the model from Hugging Face.
  `examples/turkish_quickstart/config_embeddings.yaml` states the size of its model.
- The Anthropic provider makes paid API calls and reads its credentials from the environment
  through the SDK. Never put a key in a config file. See
  [Answer generation](../README.md#answer-generation-experimental).

## The HTML report is too large

`--html` writes a compact page by default: gold evidence and retrieved passages only for questions
with a problem. Two options change only the page, never the metrics or the `--out` JSON:

```bash
# Every question with its passages (the largest page)
ragtriage run CONFIG --html report.html --html-detail full

# At most 5 retrieved results per question
ragtriage run CONFIG --html report.html --html-depth 5
```

- `--html-depth` must be between 1 and the config's `depth`; otherwise the run stops before
  retrieval with `error: --html-depth must be between 1 and the run's depth ...`.
- `--html-detail` and `--html-depth` need `--html`; otherwise:
  `error: --html-detail and --html-depth need --html`.
- When generation ran, the context sent to the model stays complete whatever `--html-depth` is, so
  those reports stay larger.

What the compact page keeps and leaves out is described in
[Report detail and size](../README.md#report-detail-and-size).

## The --out or --html path is rejected

`--out` and `--html` are checked before any retrieval or paid generation, so a bad path costs nothing.
The run stops with exit code 2:

| Message | Cause and fix |
|---|---|
| `error: --out 'results' is a folder; give a file name, for example --out results/run.json` (also `--html`) | The path names an existing folder. Add a file name. |
| `error: --out 'a/b.json' cannot be written because 'a' is a file, not a folder` (also `--html`) | A part of the path before the file name is an existing file, so the folder cannot be created. Choose another location. |
| `error: --out and --html both point to 'x'; give each its own file` | The second write would silently replace the first. Use different file names. |

Missing folders in the path are created for you.

## Statistics and paired-comparison options are rejected

`--stats`, `--baseline`, `--candidate` and `--group-stats` check their input before anything is
computed, and stop with exit code 2. The messages and what to do:

| Message | Cause and fix |
|---|---|
| `error: --baseline and --candidate must be given together` | A paired comparison needs both. Give both flags, or neither. |
| `error: unknown experiment 'x'; choose from [...]` | The name must match an experiment's `name` in the config exactly, including case, spaces and commas. Copy it from the list in the message. |
| `error: --baseline and --candidate must name different experiments` | An experiment cannot be compared with itself. The difference is always candidate minus baseline. |
| `error: --confidence only apply with --stats, ...` (also `--resamples`, `--permutations`, `--seed`) | These settings tune the statistics. Without `--stats`, `--group-stats` or `--baseline`/`--candidate` nothing would use them, so the run stops instead of ignoring them. Add one of those flags. |
| `error: --confidence must be between 0 and 1, exclusive; got 2.0` | `--confidence` is a fraction such as `0.95`, not a percentage. |
| `error: --resamples must be at least 1; got 0` (also `--permutations`) | Both counts need at least one draw. The defaults are 10000 and 100000. |
| `error: --seed must be 0 or greater; got -1` | The seed feeds numpy, which rejects negative values. Use `0` or any positive integer. |
| `error: group statistics need a group for every scored question; 21 have none, e.g. ['q01', ...]` | `--group-stats` resamples whole groups, such as source articles, so every scored question in the test set needs a `group` field. The quickstart test set has none; the XQuAD-tr one does. Without groups, use `--stats` instead. |

Quote experiment names that contain spaces:

```bash
ragtriage run examples/turkish_quickstart/config.yaml --stats \
  --baseline "fixed 300, naive" --candidate "fixed 300, prefix"
```

What the intervals and p-values mean, and what they assume, is in
[Uncertainty and paired comparison](../README.md#uncertainty-and-paired-comparison).

## The test set is rejected

The JSONL test set is read in full before anything runs, and the first bad line stops the run with
exit code 2. Every message starts with `path:LINE:`, where `LINE` is the line in the JSONL file.
Gold evidence is a character span in a document, so an evidence item needs `doc_id` plus either a
`quote` (the loader finds the span) or both `start` and `end`.

| Message | Cause and fix |
|---|---|
| `quote not found in 'doc': '...'` | The quote is not in that document. Copy it from the file exactly, including spaces, line breaks and Turkish characters such as `İ`, `ı` and `ş`. |
| `quote appears more than once in 'doc': '...'` | A quote that occurs twice is ambiguous, and guessing could label the wrong passage. Make the quote longer until it occurs once. |
| `unknown document 'x'` | `doc_id` must be the file name of a `.txt` file in `documents`, without `.txt`. |
| `evidence for 'doc' needs 'quote', or both 'start' and 'end'; missing ...` | Add the missing key. |
| `unknown key(s) [...] in evidence for 'doc'` | With `quote`, only `doc_id` and `grade` are allowed. Remove `start`/`end`, or fix the misspelled key. |
| `span [a, b) runs past end of 'doc'` | `start` and `end` are character offsets, and `end` must not exceed the document length. |
| `the same evidence span [a, b) is listed more than once for 'doc'` | Each evidence item counts as a separate gold passage, so a repeat would count twice. Delete one. |
| `... must be a whole number, not true/false` or `... not a string` | `grade`, `start` and `end` are plain JSON numbers, not `true` or `"12"`. |
| `'question': missing, add it` or `'qestion': unknown key, check the spelling` | Each line needs `id` and `question`; the optional keys are `evidence`, `reference_answer` and `group`. Any other key is rejected, so a misspelled one is caught. |
| `'id': must be a valid string` | `id`, `question`, `reference_answer` and `group` are JSON strings. Write `"id": "7"`, not `7`. |
| `'evidence' must be a list, got ...` | Use `"evidence": []` for a question the documents cannot answer. It is not `null`. |
| `duplicate question id 'x' (first used on line N)` | Question ids must be unique, because results are matched by id. |
| `Expecting property name enclosed in double quotes: ...` | The line is not valid JSON. Each line must be one complete JSON object. |
| `test set not found: ...` or `test set must be a JSONL file, but this is a folder` | Check the `dataset` path. It is relative to the config file's folder. |
| `the test set has no questions` | The file is empty or has only blank lines. |
| `no answerable examples to score` | Every question has an empty `evidence` list, so retrieval metrics have nothing to measure. Add `evidence` to at least one question. |
| `documents folder not found: ...`, `documents must be a folder of .txt files, but this is a file: ...` or `no .txt files in ...` | Point `documents` at a folder that directly contains `.txt` files; subfolders and other extensions are not read. The path is relative to the config file's folder. |
| `experiment '...' produced no chunks` | Every `.txt` file in the documents folder is empty, so there is nothing to search. Add text to at least one document. |

An empty `evidence` list is valid. It labels the question as unanswerable from this corpus, and
retrieval metrics skip it.

## The config file is rejected

The YAML file is checked in full before any model loads or any API call is made, and a problem stops
the run with exit code 2. A setting that is wrong is named by its path, so
`'experiments.0.chunker.fixed.ovrlap': unknown key, check the spelling` means the first
experiment's chunker. Several problems are joined on one line with `;`.

| Message | Cause and fix |
|---|---|
| `error: duplicate key 'k'; the later value would replace the earlier one` | The same key appears twice in one mapping, and the message gives the line. Delete one. |
| `'...': unknown key, check the spelling` | A misspelled or unknown setting, such as `ovrlap` for `overlap`. Unknown keys are errors so that a typo cannot silently fall back to a default. |
| `Input tag 'bm52' found using 'type' does not match any of the expected tags: 'bm25', 'vector'` | The `type` of a chunker, retriever or embedder is misspelled. The message lists the valid values. |
| `got a yes/no value (True), not a number or text` | YAML reads `yes`, `no`, `on`, `off`, `true` and `false` as booleans. Use a number or a quoted string. |
| `...: must be a finite number` | `.nan` and `.inf` are rejected for BM25, timeout and price settings. |
| `depth (5) must exceed k (5), or ranking failures cannot be told apart from retrieval failures` | Only the top `k` chunks go to the generator, and the failure types need results deeper than that. Raise `depth` or lower `k`. |
| `duplicate experiment names: [...]` | Experiment names label the rows of every table, so each must be unique. |
| `experiment name must not be blank` or `model must not be blank` | A name made only of spaces counts as empty. |
| `config path '...' is a folder; give the YAML file itself` | Pass the `.yaml` file, not its folder. |
| `...: not valid UTF-8 (...); save the file as UTF-8` | Re-save the file as UTF-8, for example in the editor's encoding menu. |
| `cache path '...' is a directory; give a file name` | `generation.cache.path` must name a file such as `.ragtriage_cache/responses.sqlite`. |
