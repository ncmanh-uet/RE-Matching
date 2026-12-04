"""Coordinate replay and checkpoint inference for an I/O workbench run."""
from importlib.util import find_spec
import os
from pathlib import Path

from core import HERE, InputCard


def checkpoint_available():
    setting = os.getenv("REMATCH_CHECKPOINT")
    folder = HERE.parent / "model" / "checkpoint" / "bert"
    paths = [Path(setting).expanduser()] if setting else [
        folder / "best_dev.pt", folder / "best_dev.zip", folder / "best_dev",
    ]
    return (all(find_spec(name) is not None for name in ("torch", "transformers", "sklearn", "numpy"))
            and any(path.is_file() or (path / "data.pkl").is_file() for path in paths))


def run_studio(config, study, checkpoint_loader):
    if not isinstance(config, dict):
        raise ValueError("Cấu hình suy luận không hợp lệ.")
    domain = config.get("domain")
    if not isinstance(domain, str) or domain not in study["domains"]:
        raise ValueError("Tập dữ liệu không hợp lệ.")
    entries = config.get("cards")
    if not isinstance(entries, list) or not 1 <= len(entries) <= 8:
        raise ValueError("Mỗi hồ sơ có từ 1 đến 8 câu.")
    cards = [InputCard.parse(value) for value in entries]
    if len({card.id for card in cards}) != len(cards):
        raise ValueError("Mã câu bị trùng.")
    saved = [case for case in study["cases"] if case["domain"] == domain]
    out, live = {}, []
    for card in cards:
        inputs = card.as_input()
        base = next((case for case in saved if all(case[key] == value for key, value in inputs.items())), None)
        if base is None:
            live.append(card)
        else:
            out[card.id] = dict(base=base["id"], mode="replay")
    if live:
        if not checkpoint_available():
            raise ValueError("Câu hoặc span mới cần môi trường đã cài thư viện mô hình và trọng số BERT seed 46.")
        traces = checkpoint_loader(study["checkpoint_sha256"]).trace_many(
            [card.as_input() for card in live], study["domains"][domain])
        for card, trace in zip(live, traces, strict=True):
            out[card.id] = dict(case=dict(card.as_input(), **trace, domain=domain, gold=None,
                                          source="Câu tùy chỉnh", mode="live"))
    return out
