"""Illustrative vectors and the matching calculations used by this demo."""

from dataclasses import dataclass
from math import exp, hypot, tanh
import re


@dataclass(frozen=True)
class Relation:
    label: str
    meaning: str
    head_types: tuple[str, str]
    tail_types: tuple[str, str]
    vectors: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Example:
    title: str
    before: str
    head: str
    between: str
    tail: str
    after: str
    gold: str
    raw: tuple[float, float]
    candidates: tuple[Relation, ...]


ORG = ("organization", "company")
PERSON = ("person", "individual")
PLACE = ("place", "location")
EVENT = ("event", "incident")

APPLE = Example("Apple · vị trí tổ chức", "", "Apple", ", situated at ", "California",
                ", is a great company.", "located_in", (1.0, 0.65), (
    Relation("located_in", "organization is located in place", ORG, PLACE, ((1, .5), (1, 0), (0, 1))),
    Relation("born_in", "person was born in place", PERSON, PLACE, ((.15, 1), (1, 0), (.7, .72))),
    Relation("charged_with", "person is charged with event", PERSON, EVENT, ((.15, 1), (-.2, 1), (-1, -.1))),
))
LINA = Example("Lina · nơi sinh và nơi làm việc", "", "Lina", " was born in ", "Da Nang",
               " during a work trip by her mother.", "P19", (1.25, .5), (
    Relation("P937", "place of work", PERSON, PLACE, ((1, .5), (1, 0), (.05, 1))),
    Relation("P19", "place of birth", PERSON, PLACE, ((1, .5), (1, 0), (1, .55))),
    Relation("residence", "place where a person lives", PERSON, PLACE, ((1, .5), (1, 0), (-.8, .5))),
))
EXAMPLES = (APPLE, LINA)


def pretty(values):
    return "[" + ", ".join(f"{0.0 if abs(x) < 0.00005 else x:.4f}" for x in values) + "]"


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine(a, b):
    return dot(a, b) / (hypot(*a) * hypot(*b) or 1)


def project(a, b):
    coefficient = dot(a, b) / max(dot(b, b), 2 ** -23)
    return tuple(coefficient * x for x in b)


def activate(vector):
    return tuple(map(tanh, vector))


def embed(example):
    """Generate toy hidden states and follow the operations in the paper and repo."""
    tagged = [("[CLS]", "khác")]
    for part, entity, marker, kind in (
        (example.before, example.head, "#", "head"),
        (example.between, example.tail, "@", "tail"),
    ):
        tagged.extend((token, "khác") for token in re.findall(r"\w+|[^\w\s]", part))
        tagged.extend(((marker, f"mở {kind}"), (entity, kind), (marker, "khác")))
    tagged.extend((token, "khác") for token in re.findall(r"\w+|[^\w\s]", example.after))
    tagged.append(("[SEP]", "khác"))
    query = (1.4, 0)
    states = [(0.9, 0.4) if kind.endswith("head") else (0.9, -0.4) if kind.endswith("tail") else (0.2, 0)
              for _, kind in tagged]
    logits = [dot(query, state) for state in states]
    exponentials = list(map(exp, logits))
    total = sum(exponentials)
    attention = [value / total for value in exponentials]
    terms = [tuple(weight * value for value in state) for weight, state in zip(attention, states)]
    common = tuple(map(sum, zip(*terms)))
    removed = project(example.raw, common)
    residual = tuple(x - y for x, y in zip(example.raw, removed))
    projected = project(example.raw, residual)

    def pool(selected_kind):
        masked = [state if kind == selected_kind else (0, 0)
                  for (_, kind), state in zip(tagged, states)]
        return tuple(map(max, zip(*masked)))

    return {
        "tokens": tagged, "states": states, "query": query, "logits": logits,
        "attention": attention, "terms": terms, "common": common,
        "head": activate(pool("head")), "tail": activate(pool("tail")),
        "markers": pool("mở head") + pool("mở tail"),
        "removed": removed, "residual": residual, "projected": projected,
        "context": activate(projected),
    }


def weights(alpha):
    return (alpha, alpha, 1 - 2 * alpha)


def rank(example, encoded, alpha=.33, filtered=True):
    context = encoded["context"] if filtered else activate(example.raw)
    vectors = (encoded["head"], encoded["tail"], context)
    rows = []
    for relation in example.candidates:
        scores = tuple(cosine(a, b) for a, b in zip(vectors, relation.vectors))
        parts = tuple(a * b for a, b in zip(scores, weights(alpha)))
        rows.append({"label": relation.label, "scores": scores, "parts": parts, "total": sum(parts)})
    return sorted(rows, key=lambda row: row["total"], reverse=True)
