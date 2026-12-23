"""The YAML experiment file. Typos and impossible settings fail here, before any model loads."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ragtriage.pipelines.chunking import validate_fixed


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _no_bool_for_numbers(cls, data: object) -> object:
        # YAML turns `yes` and `true` into booleans, and pydantic would read them as 1.
        if isinstance(data, dict):
            for name, field in cls.model_fields.items():
                if isinstance(data.get(name), bool) and field.annotation is not bool:
                    raise ValueError(
                        f"{name}: got a yes/no value ({data[name]}), not a number or text"
                    )
        return data


def _not_blank(value: str) -> str:
    # A name made only of whitespace passes `min_length=1` but still fails much later, at model
    # load or at the first API call.
    if not value.strip():
        raise ValueError("model must not be blank")
    return value


class FixedChunker(_Spec):
    type: Literal["fixed"]
    size: int
    overlap: int = 0

    @model_validator(mode="after")
    def _check(self) -> Self:
        validate_fixed(self.size, self.overlap)
        return self


class RecursiveChunker(FixedChunker):
    type: Literal["recursive"]  # type: ignore[assignment]


class SentenceChunker(_Spec):
    type: Literal["sentence"]
    max_chars: int = Field(ge=1)
    overlap_sentences: int = Field(default=0, ge=0)


ChunkerSpec = Annotated[
    FixedChunker | RecursiveChunker | SentenceChunker, Field(discriminator="type")
]


class HashingEmbedderSpec(_Spec):
    type: Literal["hashing"]
    # One float32 per dimension per chunk, so a typo like an extra zero must fail here and not as a
    # MemoryError in the middle of the run.
    dim: int = Field(default=16384, ge=1, le=1_048_576)
    ngram_min: int = Field(default=3, ge=1)
    ngram_max: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.ngram_min > self.ngram_max:
            raise ValueError(f"ngram_min {self.ngram_min} exceeds ngram_max {self.ngram_max}")
        return self


class SentenceTransformerSpec(_Spec):
    type: Literal["sentence_transformers"]
    model: str = Field(min_length=1)
    query_prefix: str = ""
    document_prefix: str = ""
    batch_size: int = Field(default=32, ge=1)

    _model_not_blank = field_validator("model")(_not_blank)


EmbedderSpec = Annotated[HashingEmbedderSpec | SentenceTransformerSpec, Field(discriminator="type")]


class BM25Spec(_Spec):
    type: Literal["bm25"]
    tokenizer: Literal["naive", "turkish", "turkish_prefix"] = "turkish"
    k1: float = Field(default=1.5, ge=0, allow_inf_nan=False)
    b: float = Field(default=0.75, ge=0, le=1, allow_inf_nan=False)


class VectorSpec(_Spec):
    type: Literal["vector"]
    embedder: EmbedderSpec


RetrieverSpec = Annotated[BM25Spec | VectorSpec, Field(discriminator="type")]


class Experiment(_Spec):
    name: str
    chunker: ChunkerSpec
    retriever: RetrieverSpec

    @field_validator("name")
    @classmethod
    def _name_not_blank(cls, value: str) -> str:
        # Names label rows in tables and reports, so whitespace alone is as bad as nothing.
        if not value.strip():
            raise ValueError("experiment name must not be blank")
        return value


class PriceSpec(_Spec):
    """USD per million tokens. Prices change, so they are never built in."""

    input_per_mtok: float = Field(ge=0, allow_inf_nan=False)
    output_per_mtok: float = Field(ge=0, allow_inf_nan=False)


class AnthropicSpec(_Spec):
    provider: Literal["anthropic"]
    model: str = Field(min_length=1)
    max_tokens: int = Field(default=16000, ge=1)
    # Omitted means the model's own default. This Anthropic spec has no temperature field because
    # current Claude models reject sampling parameters; other providers' specs may have one.
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    # Retries are done by the SDK, and only there.
    max_retries: int = Field(default=2, ge=0)
    timeout_s: float = Field(default=120.0, gt=0, allow_inf_nan=False)
    price_per_mtok: PriceSpec | None = None

    _model_not_blank = field_validator("model")(_not_blank)


class CacheSpec(_Spec):
    """A local SQLite cache of validated responses. Entries are plain text."""

    enabled: bool = True
    # Relative paths are resolved against the config file, like `documents` and `dataset`.
    path: Path = Path(".ragtriage_cache/responses.sqlite")


class RelevanceSpec(_Spec):
    """Answer relevance. The embedder is required: nothing is chosen or downloaded silently."""

    judge: AnthropicSpec
    embedder: EmbedderSpec


class GenerationSpec(_Spec):
    """Answer each question from the top-k retrieved chunks of every experiment."""

    generator: AnthropicSpec
    # Optional faithfulness judge. It sees the answer and the chunks the generator saw, never the
    # labels. A different model from the generator reduces, but does not remove, self-preference.
    judge: AnthropicSpec | None = None
    # Optional answer relevance, independent of the faithfulness judge above.
    relevance: RelevanceSpec | None = None
    # Omitted or disabled means no cache: every run makes every call.
    cache: CacheSpec | None = None


class EvalConfig(_Spec):
    documents: Path
    dataset: Path
    k: int = Field(default=5, ge=1)
    depth: int = 20
    min_overlap: float = Field(default=0.5, gt=0, le=1)
    experiments: tuple[Experiment, ...] = Field(min_length=1)
    generation: GenerationSpec | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.depth <= self.k:
            raise ValueError(
                f"depth ({self.depth}) must exceed k ({self.k}), "
                "or ranking failures cannot be told apart from retrieval failures"
            )
        names = [experiment.name for experiment in self.experiments]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate experiment names: {duplicates}")
        return self


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects a repeated key instead of silently keeping the last value."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[object, object]:
        seen: set[object] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if isinstance(key, str) and key in seen:
                raise yaml.constructor.ConstructorError(
                    None,
                    None,
                    f"duplicate key {key!r}; the later value would replace the earlier one",
                    key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_config(path: str | Path) -> EvalConfig:
    """Read a config file. Relative paths inside it are relative to the file, not the shell."""
    path = Path(path)
    if path.is_dir():
        raise ValueError(f"config path {str(path)!r} is a folder; give the YAML file itself")
    try:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.load(handle, Loader=_UniqueKeyLoader)
    except FileNotFoundError as error:
        raise ValueError(
            f"config file not found: {str(path)!r} (relative to the current folder)"
        ) from error
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{path}: not valid UTF-8 ({error.reason}); save the file as UTF-8"
        ) from error
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    config = EvalConfig.model_validate(raw)
    base = path.resolve().parent
    generation = config.generation
    if generation is not None and generation.cache is not None:
        cache_path = base / generation.cache.path
        if generation.cache.enabled and cache_path.is_dir():
            raise ValueError(
                f"{path}: cache path {str(cache_path)!r} is a directory; "
                "give a file name, for example .ragtriage_cache/responses.sqlite"
            )
        cache = generation.cache.model_copy(update={"path": cache_path})
        generation = generation.model_copy(update={"cache": cache})
    return config.model_copy(
        update={
            "documents": base / config.documents,
            "dataset": base / config.dataset,
            "generation": generation,
        }
    )
