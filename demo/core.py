"""Definitions shared by the Streamlit host and inference coordinator."""
from dataclasses import dataclass
from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent


def load_study():
    return json.loads((HERE / "data" / "study.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class InputCard:
    id: str
    words: list[str]
    head: list[int]
    tail: list[int]

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or not isinstance(value.get("id"), str):
            raise ValueError("Mã câu không hợp lệ.")
        key = value["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", key):
            raise ValueError("Mã câu không hợp lệ.")
        sentence = value.get("sentence")
        if not isinstance(sentence, str) or len(sentence) > 6000:
            raise ValueError(f"{key}: câu phải dài tối đa 6.000 ký tự.")
        words = sentence.split()
        if not 2 <= len(words) <= 512:
            raise ValueError(f"{key}: cần từ 2 đến 512 token cách nhau bằng dấu cách.")
        spans = []
        for role in ("head", "tail"):
            span = value.get(role)
            if (not isinstance(span, list) or len(span) != 2
                    or any(type(index) is not int for index in span)
                    or not 0 <= span[0] < span[1] <= len(words)):
                raise ValueError(f"{key}: hãy chọn đủ span {role.upper()} trong câu.")
            spans.append(span)
        return cls(key, words, *spans)

    def as_input(self):
        return dict(sentence=self.words, head=self.head, tail=self.tail)
