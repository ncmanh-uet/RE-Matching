"""Rebuild the offline demo assets from seed-46 BERT, SBERT and validation data."""
from argparse import ArgumentParser
from hashlib import file_digest
import sys
from pathlib import Path

from engines import DIM, Engine, HERE, ROOT, WIDTH, read_json
from data_process import inverse_tokenize
from sentence_transformers import SentenceTransformer
import numpy as np
import torch
import json

sys.path.insert(0, str(ROOT))
from prepare_cross_domain import EXTRA_DESCRIPTIONS, raw_span


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                    encoding="utf-8")


def descriptions():
    name = "relation_description_addsynonym_processed.json"
    rows = {row["relation"]: row for domain in ("wikizsl", "fewrel")
            for row in read_json(ROOT / "data" / domain / "relation_description" / name)}
    for label, (context, head, tail) in EXTRA_DESCRIPTIONS.items():
        rows.setdefault(label, dict(description=context.split(), h=[head], t=[tail]))
    return rows


def build_bank(domains, model_path, output):
    rows = descriptions()
    labels = sorted({label for data in domains.values() for label in data})
    texts = [[inverse_tokenize(rows[label]["description"]),
              *("the entity types including " + " and ".join(rows[label][role]) for role in ("h", "t"))]
             for label in labels]
    torch.set_num_threads(8)
    encoder = SentenceTransformer(str(model_path), device="cpu")
    vectors = np.stack([encoder.encode(list(branch), show_progress_bar=False) for branch in zip(*texts)], axis=1)
    tokenizer = encoder.tokenizer
    bank = {}
    for label, strings, vectors_by_role in zip(labels, texts, vectors, strict=True):
        roles = []
        for text, vector in zip(strings, vectors_by_role, strict=True):
            ids = encoder.tokenize([text])["input_ids"][0].tolist()
            roles.append(dict(text=text, pieces=tokenizer.convert_ids_to_tokens(ids),
                              ids=ids, values=vector[:WIDTH].tolist(), norm=float(np.linalg.norm(vector))))
        bank[label] = roles
    np.savez_compressed(output / "prototypes.npz", labels=labels, vectors=vectors.astype(np.float32))
    return bank


def canonical_case(domain, label, index, row):
    return dict(id=f"{domain}-{label}-{index}", domain=domain, gold=label,
                sentence=row["tokens"], head=raw_span(row["h"]), tail=raw_span(row["t"]),
                source=f"val_{domain}.json / {label}[{index}]")


def cases_for(engine, domains):
    saved = read_json(ROOT / "model" / "checkpoint" / "bert" / "demo_m5.txt")["domains"]
    cases = []
    for domain, data in domains.items():
        original = saved[domain]
        candidates = original["candidates"]
        samples = [canonical_case(domain, label, index, row)
                   for label in candidates for index, row in enumerate(data[label])]
        reference = next(c for c in samples if all(c[k] == original[k] for k in ("sentence", "head", "tail", "gold")))
        title = "Weinberg và Goldman" if domain == "nyt" else "MHC và antigen presentation"
        cases.append(dict(reference, title=title, candidates=candidates, reference_prediction=original["prediction"]))

        # Search a deterministic stratified subset, keeping its original row IDs.
        subset = [sample for i, sample in enumerate(samples) if i % 100 < 24 and sample != reference]
        all_scores, all_base = [], []
        for start in range(0, len(subset), 16):
            batch = subset[start:start + 16]
            cosine = engine.cosines(engine.encode(batch), candidates)
            all_scores.extend(engine.scores(cosine))
            all_base.extend(engine.scores(cosine[..., [3, 1, 2, 0]]))
        errors, recoveries, flips = [], [], []
        for sample, scores, before in zip(subset, all_scores, all_base, strict=True):
            gold = candidates.index(sample["gold"])
            winner = scores.argmax()
            if winner != gold:
                errors.append((float(scores[winner] - scores[gold]), sample))
            elif before.argmax() != gold:
                recoveries.append((float(before.max() - before[gold]), sample))
            if before.argmax() != winner:
                flips.append((float(scores[winner] - scores[before.argmax()]), sample))
        # Choose an error where the winner and gold are close enough to compare.
        _, error = min(errors, key=lambda entry: abs(entry[0] - .012))
        cases.append(dict(error, title="Lỗi NYT" if domain == "nyt" else "Lỗi PubMed", candidates=candidates))
        if domain == "nyt":
            if recoveries:
                _, extra = max(recoveries, key=lambda entry: entry[0])
                title = "NYT · phép chiếu đổi nhãn"
            elif alternate := [entry for entry in flips if entry[1] != error]:
                _, extra = max(alternate, key=lambda entry: entry[0])
                title = "NYT · phép chiếu đổi nhãn"
            else:
                _, extra = max(errors, key=lambda entry: entry[0])
                title = "NYT · đối thủ vượt xa nhãn gốc"
            cases.append(dict(extra, title=title, candidates=candidates))
    return sorted(cases, key=lambda c: ("reference_prediction" not in c, c["domain"] != "nyt"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sbert", default="sentence-transformers/stsb-bert-base")
    args = parser.parse_args()
    output = HERE / "data"
    output.mkdir(exist_ok=True)
    domains = {name: read_json(ROOT / "data" / f"val_{name}.json") for name in ("nyt", "pubmed")}
    bank = build_bank(domains, args.sbert, output)
    print(f"Encoded {len(bank)} relations with Sentence-BERT", flush=True)
    engine = Engine()
    cases = cases_for(engine, domains)
    for case in cases:
        case.update(engine.trace(case, sorted(domains[case["domain"]])))
        winner = max(case["candidates"], key=lambda label: case["scores"][label]["score"])
        if "reference_prediction" in case:
            assert winner == case["reference_prediction"], (case["id"], winner)
        print(case["title"], case["id"], case["gold"], winner, flush=True)
    write_json(output / "study.json", dict(
        cases=cases, bank=bank, domains={key: sorted(rows) for key, rows in domains.items()},
        alpha=engine.alpha, seed=engine.meta["seed"], dimension=DIM, visible_dimensions=WIDTH,
        checkpoint_sha256=engine.checkpoint_sha256, description_model=engine.meta["description_model"],
        provenance={name: file_digest_from_path(ROOT / "data" / f"val_{name}.json") for name in domains},
    ))


def file_digest_from_path(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    main()
