"""Restricted Whisper byte-BPE vocabulary for the CTC branch."""

from typing import List

import tiktoken


class WhisperCTCTokenizer:
    """Keep the first N lexical tokens, with a separate final CTC blank.

    This uses tiktoken's BPE algorithm with Whisper's original split pattern.
    The paper's SentencePiece implementation can produce different segmentations.
    """

    def __init__(self, whisper_tokenizer, vocabulary_size: int = 8000):
        if not 256 <= vocabulary_size <= whisper_tokenizer.eot:
            raise ValueError("CTC vocabulary size must cover bytes and exclude Whisper special tokens")
        ranks = {
            whisper_tokenizer.encoding.decode_single_token_bytes(index): index
            for index in range(vocabulary_size)
        }
        if {piece for piece in ranks if len(piece) == 1} != {bytes([value]) for value in range(256)}:
            raise ValueError("The CTC vocabulary must contain all 256 byte tokens")
        self.vocabulary_size = vocabulary_size
        self.blank_id = vocabulary_size
        self.whisper_tokenizer = whisper_tokenizer
        self.encoding = tiktoken.Encoding(
            name=f"whisper_ctc_{vocabulary_size}",
            pat_str=whisper_tokenizer.encoding._pat_str,
            mergeable_ranks=ranks,
            special_tokens={},
        )

    def encode(self, text: str) -> List[int]:
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, tokens: List[int]) -> str:
        if any(token < 0 or token >= self.vocabulary_size for token in tokens):
            raise ValueError("Remove blank and invalid IDs before decoding CTC tokens")
        return self.encoding.decode(tokens)

    def to_whisper_ids(self, tokens: List[int]) -> List[int]:
        return self.whisper_tokenizer.encode(
            self.decode(tokens), disallowed_special=()
        )


def get_ctc_tokenizer(config, whisper_tokenizer):
    settings = config.get("ctc_tokenizer_conf")
    output_dim = config.get("ctc_conf", {}).get("output_dim", config["output_dim"])
    if settings is None:
        if output_dim != config["output_dim"]:
            raise ValueError("A reduced CTC head requires ctc_tokenizer_conf")
        return whisper_tokenizer
    if settings.get("type") != "whisper_bpe_subset":
        raise ValueError(f"Unsupported CTC tokenizer: {settings.get('type')}")
    tokenizer = WhisperCTCTokenizer(whisper_tokenizer, settings["vocabulary_size"])
    if output_dim != tokenizer.vocabulary_size + 1:
        raise ValueError("CTC output dimension must include the lexical vocabulary and one blank")
    if config["ctc_conf"]["ctc_blank_id"] != tokenizer.blank_id:
        raise ValueError("CTC blank ID does not match the restricted tokenizer")
    return tokenizer


def to_whisper_ids(tokens, ctc_tokenizer, whisper_tokenizer):
    if ctc_tokenizer is whisper_tokenizer:
        return list(tokens)
    return ctc_tokenizer.to_whisper_ids(list(tokens))
