"""Loading the released text2midi checkpoint (amaai-lab/text2midi on the Hugging Face Hub).

The checkpoint's MIDI tokenizer, vocab_remi.pkl, is a pickled miditok REMI tokenizer from miditok 3.0.3. Unpickling
restores the attributes it had then without running __init__, so with a newer miditok it lacks the configuration
fields added since (use_velocities, ...) and fails when used. load_midi_tokenizer instead reads the pickle's state
without miditok's classes and builds a new REMI tokenizer with the installed miditok, with the same tokens at the same
ids as the pickled one (the ids the model was trained on).
"""

from __future__ import annotations

import inspect
import pickle

import torch
from huggingface_hub import hf_hub_download
from miditok import REMI, TokenizerConfig

from text2midi.transformer_model import Transformer

REPO_ID = "amaai-lab/text2midi"

# Transformer(...) arguments of the released checkpoint
MODEL_ARGS = dict(d_model=768, nhead=8, max_len=2048, num_decoder_layers=18, dim_feedforward=1024, use_moe=False,
                  num_experts=8)

TEXT_TOKENIZER = "google/flan-t5-base"


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class _State:
    """Stand-in for a miditok class when unpickling: keeps the pickled attributes, runs no miditok code."""

    def __setstate__(self, state):
        self.__dict__.update(state)


class _StateUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "miditok":
            return type(name, (_State,), {"__module__": module})
        return super().find_class(module, name)


def load_tokenizer_state(path: str):
    """The pickled miditok tokenizer at `path`, with every miditok object (the tokenizer, its config) replaced by a
    plain object holding its pickled attributes: e.g. .config.__dict__ for the configuration, ._vocab_base for the
    token -> id vocabulary."""
    with open(path, "rb") as f:
        return _StateUnpickler(f).load()


class _REMIWithVocab(REMI):
    """REMI whose base vocabulary is given (token strings in id order) instead of derived from the config, so the
    ids can follow an older miditok's order. The tokens must be the ones the config gives."""

    def __init__(self, tokenizer_config: TokenizerConfig, base_vocab: list[str]):
        self._given_base_vocab = base_vocab
        super().__init__(tokenizer_config)

    def _create_base_vocabulary(self) -> list[str]:
        derived = super()._create_base_vocabulary()
        if set(derived) != set(self._given_base_vocab):
            raise ValueError(
                "the installed miditok derives different tokens from this configuration: "
                f"{sorted(set(derived) - set(self._given_base_vocab))[:10]} only in the derived vocabulary, "
                f"{sorted(set(self._given_base_vocab) - set(derived))[:10]} only in the given one")
        return list(self._given_base_vocab)


def tokenizer_from_state(state) -> REMI:
    """A REMI tokenizer for the installed miditok equivalent to a pickled one (from load_tokenizer_state): the
    pickled configuration, and the pickled vocabulary with every token at the same id.

    Differences between miditok versions this accounts for:
    - configuration fields added since are left at their defaults (e.g. use_velocities=True, as velocity was always
      tokenized before it was optional);
    - pitch_range / drums_pitch_range: the upper bound used to be exclusive, it is now inclusive, so the ranges are
      taken from the Pitch / PitchDrum tokens in the vocabulary;
    - token order (e.g. Program_-1 used to come before Program_0, it now comes last): the pickled ids are kept.

    Only untrained (no BPE / Unigram / WordPiece) REMI tokenizers are supported; the text2midi one is untrained.
    """
    if type(state).__name__ != "REMI":
        raise ValueError(f"expected a pickled REMI tokenizer, got {type(state).__name__}")
    if getattr(state, "_model", None) is not None:
        raise ValueError("the pickled tokenizer is trained (BPE / Unigram / WordPiece), which is not supported")
    vocab = state._vocab_base
    config = dict(vars(state.config))
    additional = config.pop("additional_params", {}) or {}
    accepted = set(inspect.signature(TokenizerConfig.__init__).parameters)
    unknown = [k for k in config if k not in accepted]
    if unknown:
        raise ValueError(f"the installed miditok's TokenizerConfig does not take {unknown}")

    for field, prefix in (("pitch_range", "Pitch"), ("drums_pitch_range", "PitchDrum")):
        values = [int(t.split("_")[1]) for t in vocab if t.split("_")[0] == prefix]
        if values:
            config[field] = (min(values), max(values))

    special = set(config.get("special_tokens", []))
    base_vocab = [t for t in sorted(vocab, key=vocab.get) if t not in special]
    tokenizer = _REMIWithVocab(TokenizerConfig(**config, **additional), base_vocab)
    if tokenizer.vocab != vocab:
        raise ValueError("the rebuilt vocabulary does not match the pickled one")
    return tokenizer


def load_midi_tokenizer(path: str | None = None, repo_id: str = REPO_ID) -> REMI:
    """text2midi's REMI tokenizer, built for the installed miditok (see tokenizer_from_state). `path`: a local
    vocab_remi.pkl; by default the checkpoint's, from the Hub."""
    if path is None:
        path = hf_hub_download(repo_id=repo_id, filename="vocab_remi.pkl")
    return tokenizer_from_state(load_tokenizer_state(path))


def load_model(vocab_size: int, device: str | None = None, path: str | None = None,
               repo_id: str = REPO_ID) -> Transformer:
    """The text2midi Transformer with the released weights, in eval mode. `vocab_size`: the MIDI tokenizer's
    (len(load_midi_tokenizer())). `device`: by default cuda, else mps, else cpu. `path`: a local pytorch_model.bin;
    by default the checkpoint's, from the Hub."""
    device = device or default_device()
    if path is None:
        path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
    model = Transformer(vocab_size, **MODEL_ARGS, device=device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def load_pretrained(device: str | None = None, repo_id: str = REPO_ID):
    """(model, midi_tokenizer, text_tokenizer) for text2midi: the Transformer (load_model), the REMI tokenizer that
    decodes its output (load_midi_tokenizer), and the T5 tokenizer for the captions."""
    from transformers import T5Tokenizer

    midi_tokenizer = load_midi_tokenizer(repo_id=repo_id)
    model = load_model(len(midi_tokenizer), device=device, repo_id=repo_id)
    text_tokenizer = T5Tokenizer.from_pretrained(TEXT_TOKENIZER)
    return model, midi_tokenizer, text_tokenizer
