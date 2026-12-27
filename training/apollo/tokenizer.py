"""Byte-level BPE tokenizer trained only on supplied corpus text."""
import json
from collections import Counter
from pathlib import Path

from apollo.safe_files import read_regular_file, write_regular_file

SPECIAL = 4
MAX_TOKENIZER_BYTES = 16 * 1024 * 1024
MAX_MERGES = 65_536 - SPECIAL - 256


class ByteBPETokenizer:
    def __init__(self, merges=None):
        self.merges = [tuple(pair) for pair in (merges or [])]
        self.ranks = {pair: index for index, pair in enumerate(self.merges)}
        self.vocab_size = SPECIAL + 256 + len(self.merges)

    @classmethod
    def train(cls, texts, vocab_size=512, min_pair_frequency=2):
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise ValueError("vocab_size precisa ser inteiro.")
        if not SPECIAL + 256 <= vocab_size <= 65_536:
            raise ValueError("vocab_size precisa ficar entre 260 e 65536.")
        if isinstance(min_pair_frequency, bool) or not isinstance(min_pair_frequency, int) or min_pair_frequency < 1:
            raise ValueError("min_pair_frequency precisa ser um inteiro positivo.")
        sequences = [list(text.encode("utf-8")) for text in texts if text]
        merges = []
        while SPECIAL + 256 + len(merges) < vocab_size:
            counts = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            pair, count = counts.most_common(1)[0]
            if count < min_pair_frequency:
                break
            new_id = 256 + len(merges)
            merges.append(pair)
            updated = []
            for sequence in sequences:
                output = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                        output.append(new_id)
                        index += 2
                    else:
                        output.append(sequence[index])
                        index += 1
                updated.append(output)
            sequences = updated
        return cls(merges)

    def encode(self, text, add_special_tokens=True):
        ids = [SPECIAL + byte for byte in text.encode("utf-8")]
        while len(ids) > 1:
            choice = None
            rank = None
            for index in range(len(ids) - 1):
                pair = (ids[index] - SPECIAL, ids[index + 1] - SPECIAL)
                candidate_rank = self.ranks.get(pair)
                if candidate_rank is not None and (rank is None or candidate_rank < rank):
                    choice = index
                    rank = candidate_rank
            if choice is None:
                break
            ids[choice:choice + 2] = [SPECIAL + 256 + rank]
        return ([1] + ids + [2]) if add_special_tokens else ids

    def decode(self, ids, skip_special_tokens=True):
        expanded = []
        for left, right in self.merges:
            def raw(value):
                return bytes([value]) if 0 <= value < 256 else expanded[value - 256]
            expanded.append(raw(left) + raw(right))
        output = bytearray()
        for token_id in ids:
            if SPECIAL <= token_id < SPECIAL + 256:
                output.append(token_id - SPECIAL)
            elif SPECIAL + 256 <= token_id < self.vocab_size:
                output.extend(expanded[token_id - (SPECIAL + 256)])
            elif not skip_special_tokens and 0 <= token_id < SPECIAL:
                output.extend(("<special:%d>" % token_id).encode())
        return output.decode("utf-8", errors="replace")

    def save(self, path):
        payload = json.dumps(
            {"format": "apollo-byte-bpe-v1", "merges": self.merges},
            ensure_ascii=False,
        ).encode("utf-8")
        write_regular_file(path, payload, maximum_bytes=MAX_TOKENIZER_BYTES)

    @classmethod
    def load(cls, path):
        data = json.loads(read_regular_file(path, MAX_TOKENIZER_BYTES).decode("utf-8"))
        if not isinstance(data, dict) or data.get("format") != "apollo-byte-bpe-v1":
            raise ValueError("Unsupported tokenizer format")
        merges = data.get("merges")
        if not isinstance(merges, list) or len(merges) > MAX_MERGES:
            raise ValueError("Tokenizer merges inválidos ou acima do limite.")
        for index, pair in enumerate(merges):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"Merge inválido no índice {index}.")
            if any(isinstance(value, bool) or not isinstance(value, int) for value in pair):
                raise ValueError(f"IDs de merge inválidos no índice {index}.")
            maximum = 255 + index
            if any(value < 0 or value > maximum for value in pair):
                raise ValueError(f"Merge referencia token futuro/inválido no índice {index}.")
        return cls(merges)
