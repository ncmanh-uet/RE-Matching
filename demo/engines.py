"""Capture the repository model's inference and score its three output branches."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile
from hashlib import sha256
import json
import os
import sys
from threading import Lock

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoConfig, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
from entity_spans import encode_marked_sentence
from model import REMatchingModel, dot_attention, emb_proj, extract_entity
from runtime import load_checkpoint

WIDTH = 8
DIM = 768
CHECKPOINT_DIR = ROOT / "model" / "checkpoint" / "bert"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_source():
    if path := os.getenv("REMATCH_CHECKPOINT"):
        source = Path(path).expanduser().resolve()
        if source.is_file() or (source / "data.pkl").is_file():
            return source
        raise FileNotFoundError(f"REMATCH_CHECKPOINT không hợp lệ: {source}")
    for name in ("best_dev.pt", "best_dev.zip", "best_dev"):
        path = CHECKPOINT_DIR / name
        if path.is_file() or (path / "data.pkl").is_file():
            return path
    raise FileNotFoundError("Cần model/checkpoint/bert/best_dev.pt hoặc thư mục best_dev đã giải nén.")


@contextmanager
def torch_archive(source):
    if source.is_file():
        yield source
        return
    # torch.save uses a ZIP whose entries share one prefix. Repack the extracted
    # storage bytes without executing the checkpoint's pickle.
    with TemporaryDirectory(prefix="rematching-") as directory:
        path = Path(directory) / "best_dev.pt"
        with ZipFile(path, "w", compression=ZIP_STORED) as archive:
            for item in sorted(source.rglob("*")):
                if item.is_file():
                    archive.write(item, "best_dev/" + item.relative_to(source).as_posix())
        yield path


def view(vector):
    return dict(values=vector[:WIDTH].tolist(), norm=float(vector.norm()))


def state_fingerprint(model):
    digest = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}|{array.dtype.str}|{array.shape}\n".encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


class Engine:
    def __init__(self, prototype_path=HERE / "data" / "prototypes.npz", *, expected_sha256=None):
        self.meta = read_json(CHECKPOINT_DIR / "best_dev.pt.txt")
        self.alpha = self.meta["alpha"]
        self.tokenizer = AutoTokenizer.from_pretrained(HERE / "assets" / "bert", local_files_only=True)
        config = AutoConfig.from_pretrained(HERE / "assets" / "bert", num_labels=75, local_files_only=True)
        config.margin, config.alpha = self.meta["gamma"], self.alpha
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        self.model = REMatchingModel(config).eval()
        with torch_archive(checkpoint_source()) as path:
            load_checkpoint(self.model, path)
        self.checkpoint_sha256 = state_fingerprint(self.model)
        if expected_sha256 and self.checkpoint_sha256 != expected_sha256:
            raise ValueError("Trọng số BERT không khớp checkpoint đã ghi trace.")
        with np.load(prototype_path, allow_pickle=False) as data:
            self.labels = data["labels"].tolist()
            self.prototypes = data["vectors"]
        if self.prototypes.shape != (len(self.labels), 3, DIM):
            raise ValueError("Sai kích thước vector mô tả.")
        self.lock = Lock()

    def _encode(self, words, head, tail):
        ids, markers, h, t = encode_marked_sentence(
            words, head, tail, self.tokenizer, self.meta["max_length"], 0)
        if not h or not t:
            raise ValueError("Head và tail cần chứa ít nhất một WordPiece.")
        return ids, markers, h, t

    @torch.inference_mode()
    def encode(self, cases, *, capture=False):
        encoded = [self._encode(c["sentence"], c["head"], c["tail"]) for c in cases]
        lengths = [len(row[0]) for row in encoded]
        ids = torch.zeros((len(encoded), max(lengths)), dtype=torch.long)
        attention, m_head, m_tail, e_head, e_tail = [torch.zeros_like(ids) for _ in range(5)]
        for i, (tokens, marks, h, t) in enumerate(encoded):
            ids[i, :len(tokens)] = torch.tensor(tokens)
            attention[i, :len(tokens)] = 1
            m_head[i, marks[0]], m_tail[i, marks[1]] = 1, 1
            e_head[i, h], e_tail[i, t] = 1, 1

        # Hooks see the actual forward values. The lock keeps concurrent Streamlit
        # sessions from sharing hook state or observing another user's activations.
        seen = {}
        with self.lock:
            hooks = [
                self.model.bert.register_forward_hook(lambda _, __, out: seen.update(hidden=out[0])),
                self.model.fclayer.register_forward_hook(lambda _, __, out: seen.update(raw=out)),
            ]
            try:
                _, context, head, tail = self.model(ids, attention, m_head, m_tail, e_head, e_tail)
            finally:
                for hook in hooks:
                    hook.remove()
        hidden, raw = seen["hidden"], seen["raw"]
        branches = (context, head, tail, raw.tanh())
        if not capture:
            return branches

        query = self.model.code.weight
        logits = (query @ hidden.transpose(-1, -2)).squeeze(1)
        weights = logits.masked_fill(~attention.bool(), -100000).softmax(dim=-1)
        common = dot_attention(query, hidden, hidden, attention)
        removed = emb_proj(raw, common)
        residual = raw - removed
        projected = emb_proj(raw, residual)
        pooled_h = extract_entity(hidden, e_head)
        pooled_t = extract_entity(hidden, e_tail)
        torch.testing.assert_close(context, projected.tanh())
        torch.testing.assert_close(head, pooled_h.tanh())
        torch.testing.assert_close(tail, pooled_t.tanh())
        torch.testing.assert_close(common, (weights[:, None, :] @ hidden).squeeze(1))

        traces = []
        for i, (tokens, marks, h, t) in enumerate(encoded):
            x, c, r = raw[i], common[i], residual[i]
            common_axis = c / c.norm().clamp_min(1e-12)
            orthogonal = r - r.dot(common_axis) * common_axis
            orthogonal_axis = orthogonal / orthogonal.norm().clamp_min(1e-12)
            plane = [float(x.dot(common_axis)), float(x.dot(orthogonal_axis))]
            n = len(tokens)
            traces.append(dict(
                ids=tokens, pieces=self.tokenizer.convert_ids_to_tokens(tokens), markers=marks,
                head=h, tail=t, hidden=hidden[i, :n, :WIDTH].tolist(),
                logit=logits[i, :n].tolist(), attention=weights[i, :n].tolist(), query=view(query[0]),
                raw=view(x), common=view(c), removed=view(removed[i]), residual=view(r),
                projected=view(projected[i]), context=view(context[i]), unprojected=view(branches[3][i]),
                head_pooled=view(pooled_h[i]),
                tail_pooled=view(pooled_t[i]), head_final=view(head[i]), tail_final=view(tail[i]),
                orthogonal_dot=float(r.dot(c)), plane=plane,
            ))
        return branches, traces

    def cosines(self, branches, candidates):
        bank = self.prototypes[[self.labels.index(label) for label in candidates]]
        return np.stack([cosine_similarity(bank[:, i], vector.numpy()).T
                         for i, vector in zip((0, 1, 2, 0), branches)], axis=-1)

    def scores(self, cosine):
        return ((1 - 2 * self.alpha) * cosine[..., 0] + self.alpha * cosine[..., 1]
                + self.alpha * cosine[..., 2])

    def trace_many(self, cases, candidates):
        branches, traces = self.encode(cases, capture=True)
        cosines = self.cosines(branches, candidates)
        scores = self.scores(cosines)
        return [
            dict(trace=trace, scores={label: dict(cosines=cosine.tolist(), score=float(score))
                                     for label, cosine, score in zip(candidates, values, totals, strict=True)})
            for trace, values, totals in zip(traces, cosines, scores, strict=True)
        ]

    def trace(self, case, candidates):
        return self.trace_many([case], candidates)[0]
