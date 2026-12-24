"""Text to the numbers that the reading networks take.

A tokenizer is a list of words (pieces of text, numbered in their order) and a list of what is joined to what, most
common first. Both lists are Qwen's, Apache-2.0: see qwen_merges.LICENSE in stages/assets. Wan's reader has its own way.
"""

from __future__ import annotations

import lzma
import struct
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
MARKS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
         "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
         "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>",
         "<|file_sep|>", "<tool_response>", "</tool_response>", "<think>", "</think>"]
SOUNDS = ["<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"]
# How text is cut before pieces are joined: words with what stands before them, single digits, signs, line ends, spaces.
CUT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?LETTERS+|\p{N}| ?[^\sLETTER\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def _built(words: list[str], pairs: list[tuple[str, str]], marks: list[str], cut: str):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

    made = Tokenizer(models.BPE(vocab={word: i for i, word in enumerate(words)}, merges=pairs))
    made.normalizer = normalizers.NFC()
    made.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(cut), "isolated"),
                                                  pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    made.decoder = decoders.ByteLevel()
    made.add_tokens([AddedToken(mark, normalized=False, special=mark.startswith("<|")) for mark in marks])
    return made


def _pairs(lines: list[str]) -> list[tuple[str, str]]:
    return [tuple(line.split(" ")) for line in lines if line and not line.startswith("#version")]


def qwen3():
    """Qwen 2.5 and 3. The words follow from what is joined: the 256 bytes, then every joined pair in its order."""
    pairs = _pairs((ASSETS / "qwen_merges.txt").read_text(encoding="utf-8").split("\n"))
    shown = [*range(33, 127), *range(161, 173), *range(174, 256)]  # bytes that stand for themselves; the others get a sign from 256 on
    signs = [chr(b) for b in shown] + [chr(256 + i) for i in range(256 - len(shown))]
    return _built([*signs, *("".join(pair) for pair in pairs)], pairs, MARKS, CUT.replace("LETTERS", r"\p{L}").replace("LETTER", r"\p{L}"))


def qwen35():
    """Qwen 3.5, with more words, in an order of their own. An accent on its own counts as a letter here."""
    words, pairs = lzma.decompress((ASSETS / "qwen35_words.txt.xz").read_bytes()).decode("utf-8").split("\n\n")
    return _built(words.split("\n"), _pairs(pairs.split("\n")), MARKS + SOUNDS, CUT.replace("LETTERS", r"[\p{L}\p{M}]").replace("LETTER", r"\p{L}\p{M}"))


def _fields(raw: bytes):
    """The numbered fields of a protobuf message."""
    at = 0

    def whole() -> int:
        nonlocal at
        out = shift = 0
        while True:
            byte = raw[at]
            at += 1
            out |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return out

    while at < len(raw):
        key = whole()
        kind = key & 7
        if kind == 0:
            yield key >> 3, whole()
            continue
        size = {1: 8, 5: 4}.get(kind) or whole()
        yield key >> 3, raw[at:at + size]
        at += size


def umt5(model: bytes):
    """The reader of Wan: a SentencePiece model, which lies in the reader's own file. It takes a text as it is, signs it does
    not know byte by byte. Each text gets the mark for its end."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, processors

    pieces, marks, unknown = [], [], 0
    for number, value in _fields(model):
        if number == 1:
            about = dict(_fields(value))
            if about.get(3) == 2:
                unknown = len(pieces)
            elif about.get(3) == 4:
                marks.append(about[1].decode("utf-8"))
            pieces.append((about[1].decode("utf-8"), struct.unpack("<f", about[2])[0]))
    made = Tokenizer(models.Unigram(pieces, unk_id=unknown, byte_fallback=True))
    made.add_tokens([AddedToken(mark, normalized=False) for mark in marks])
    made.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    made.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Metaspace(prepend_scheme="always", split=False)])
    made.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", made.token_to_id("</s>"))])
    return made
