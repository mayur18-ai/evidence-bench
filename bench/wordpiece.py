"""Minimal English WordPiece tokenizer for single sequences and query/paper pairs."""
import json
import unicodedata as ud
from functools import lru_cache

import numpy as np

from .assets import CACHE


def words(text):
    chars = []
    for char in text:
        if char.isspace():
            chars.append(" ")
        elif ud.category(char)[0] != "C" and char != "\ufffd":
            chars.append(char)
    word = []
    for char in ud.normalize("NFD", "".join(chars).lower()):
        if ud.category(char) == "Mn":
            continue
        sep = (ud.category(char).startswith("P") or
               (char.isascii() and not char.isalnum()) or
               "\u4e00" <= char <= "\u9fff")
        if sep:
            if word:
                yield "".join(word)
                word.clear()
            if char != " ":
                yield char
        else:
            word.append(char)
    if word:
        yield "".join(word)


class WordPiece:
    def __init__(self):
        model = json.loads((CACHE / "tokenizer.json").read_text(encoding="utf8"))["model"]
        self.vocab = model["vocab"]
        self.limit = model["max_input_chars_per_word"]

    @lru_cache(maxsize=32768)
    def pieces(self, token):
        if len(token) > self.limit:
            return (self.vocab["[UNK]"],)
        ids = []
        start = 0
        while start < len(token):
            for end in range(len(token), start, -1):
                part = ("##" if start else "") + token[start:end]
                if part in self.vocab:
                    ids.append(self.vocab[part])
                    start = end
                    break
            else:
                return (self.vocab["[UNK]"],)
        return tuple(ids)

    def tokens(self, text, limit):
        ids = []
        for token in words(text):
            ids.extend(self.pieces(token))
            if len(ids) >= limit:
                break
        return ids[:limit]

    def pairs(self, query, texts, limit=256):
        query_ids = self.tokens(query, min(64, limit - 4))
        prefix = [self.vocab["[CLS]"], *query_ids, self.vocab["[SEP]"]]
        rows = [prefix + self.tokens(text, limit - len(prefix) - 1) + [self.vocab["[SEP]"]]
                for text in texts]
        matrix, mask = self.pad(rows)
        segments = mask.copy()
        segments[:, :len(prefix)] = 0
        return {"input_ids": matrix, "attention_mask": mask, "token_type_ids": segments}

    def batch(self, texts, limit):
        rows = []
        for text in texts:
            rows.append([self.vocab["[CLS]"], *self.tokens(text, limit - 2), self.vocab["[SEP]"]])
        return self.pad(rows)

    @staticmethod
    def pad(rows):
        matrix = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
        for i, row in enumerate(rows):
            matrix[i, :len(row)] = row
        return matrix, (matrix != 0).astype(np.int64)
