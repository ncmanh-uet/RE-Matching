"""Prepare class-disjoint Re-TACRED splits from KnowPrompt's published files."""

from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
from urllib.request import urlopen


REVISION = "5f1ce468c33d9d8f4067a3edd70bbf810bc5fff4"
SOURCE = f"https://raw.githubusercontent.com/zjunlp/KnowPrompt/{REVISION}/dataset/retacred"
HASHES = {
    "rel2id.json": "bedf6ac6216a4098a0d174c610dec086d59ae455b5fb81dbd48a8d16ce83ce89",
    "train.txt": "9a86b204352f511dfe11d13f2f0f8cdfce18cf8a2a8af8e5f686c2165a53aa94",
    "val.txt": "2b1074d7660a83a7436d589bc00ba194cc278f565b8a9b3ad7614b7dd81069c6",
    "test.txt": "152487cec30c2460e27b1e6c0e9036bb9f9df1a2f66d53d23a55783fe6ff5ec1",
}
SPLITS = (40, 41, 42, 43, 44)
EXCLUDED = "no_relation"

# Prompts define the TACRED subject -> object roles without inspecting labelled examples.
DESCRIPTIONS = {
    "org:alternate_names": ("The organization is also known by this name.", "organization", "organization name"),
    "org:city_of_branch": ("The organization has a branch in this city.", "organization", "city"),
    "org:country_of_branch": ("The organization has a branch in this country.", "organization", "country"),
    "org:dissolved": ("The organization was dissolved on this date.", "organization", "date"),
    "org:founded": ("The organization was founded on this date.", "organization", "date"),
    "org:founded_by": ("The person or organization founded the organization.", "organization", "person or organization"),
    "org:member_of": ("The first organization is a member of the second organization.", "organization", "organization"),
    "org:members": ("The person or organization is a member of the organization.", "organization", "person or organization"),
    "org:number_of_employees/members": ("The organization has this many employees or members.", "organization", "number"),
    "org:political/religious_affiliation": ("The organization is affiliated with this political or religious group or ideology.", "organization", "political or religious affiliation"),
    "org:shareholders": ("The person or organization owns shares in the organization.", "organization", "person or organization"),
    "org:stateorprovince_of_branch": ("The organization has a branch in this state or province.", "organization", "state or province"),
    "org:top_members/employees": ("The person is a senior member or employee of the organization.", "organization", "person"),
    "org:website": ("This web address is the organization's website.", "organization", "website URL"),
    "per:age": ("The person's age is this number of years.", "person", "age"),
    "per:cause_of_death": ("The person died from this cause.", "person", "cause of death"),
    "per:charges": ("The person was charged with this offense.", "person", "criminal charge"),
    "per:children": ("The second person is a child of the first person.", "person", "child"),
    "per:cities_of_residence": ("The person lives or lived in this city.", "person", "city"),
    "per:city_of_birth": ("The person was born in this city.", "person", "city"),
    "per:city_of_death": ("The person died in this city.", "person", "city"),
    "per:countries_of_residence": ("The person lives or lived in this country.", "person", "country"),
    "per:country_of_birth": ("The person was born in this country.", "person", "country"),
    "per:country_of_death": ("The person died in this country.", "person", "country"),
    "per:date_of_birth": ("The person was born on this date.", "person", "date"),
    "per:date_of_death": ("The person died on this date.", "person", "date"),
    "per:employee_of": ("The person works or worked for this organization.", "person", "organization"),
    "per:identity": ("The second mention identifies the same person as the first mention.", "person", "person or person name"),
    "per:origin": ("The person has this national or ethnic origin.", "person", "nationality or ethnicity"),
    "per:other_family": ("The second person is another relative of the first person.", "person", "relative"),
    "per:parents": ("The second person is a parent of the first person.", "person", "parent"),
    "per:religion": ("The person follows this religion.", "person", "religion"),
    "per:schools_attended": ("The person attended this school or educational institution.", "person", "educational institution"),
    "per:siblings": ("The two people are siblings.", "person", "sibling"),
    "per:spouse": ("The second person is or was the spouse of the first person.", "person", "spouse"),
    "per:stateorprovince_of_birth": ("The person was born in this state or province.", "person", "state or province"),
    "per:stateorprovince_of_death": ("The person died in this state or province.", "person", "state or province"),
    "per:stateorprovinces_of_residence": ("The person lives or lived in this state or province.", "person", "state or province"),
    "per:title": ("The person holds or held this title or position.", "person", "title or position"),
}


def fetch_source(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        path = folder / name
        if not path.exists():
            with urlopen(f"{SOURCE}/{name}", timeout=90) as response:
                content = response.read()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Unexpected checksum for {name}")
            path.write_bytes(content)
        with path.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected checksum for {path}")


def read_examples(folder):
    labels = json.loads((folder / "rel2id.json").read_text(encoding="utf-8"))
    if len(labels) != 40 or set(labels) - {EXCLUDED} != DESCRIPTIONS.keys() or EXCLUDED not in labels:
        raise ValueError("Expected KnowPrompt's 39 positive relations and no_relation")
    examples = []
    counts = {}
    for name in ("train", "val", "test"):
        counts[name] = Counter()
        with (folder / f"{name}.txt").open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = literal_eval(line)
                label = row["relation"]
                counts[name][label] += 1
                if label not in labels:
                    raise ValueError(f"Unknown label at {name}:{number}: {label}")
                if label == EXCLUDED:
                    continue
                words = row["token"]
                head, tail = (row[role]["pos"] for role in ("h", "t"))
                if any(not 0 <= start < end <= len(words) for start, end in (head, tail)):
                    raise ValueError(f"Invalid half-open span at {name}:{number}")
                examples.append(dict(sentence=words, head=head, tail=tail, relation=label,
                                     source=f"{name}:{number}"))
    if {row["relation"] for row in examples} != DESCRIPTIONS.keys():
        raise ValueError("Expected at least one sample for every positive relation")
    return examples, counts


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def prepare(raw, output, m, splits=SPLITS):
    if m not in (5, 10, 15) or not splits or len(set(splits)) != len(splits):
        raise ValueError("Expected m=5, 10 or 15 and a nonempty set of unique split seeds")
    fetch_source(raw)
    examples, counts = read_examples(raw)
    output.mkdir(parents=True, exist_ok=True)
    descriptions = [dict(relation=key, description=description.split(), h=[head], t=[tail])
                    for key, (description, head, tail) in sorted(DESCRIPTIONS.items())]
    write_json(output / "relation_descriptions.json", descriptions)
    for seed in splits:
        labels = sorted(DESCRIPTIONS)
        random.Random(seed).shuffle(labels)
        parts = {"dev": labels[:5], "test": labels[5:5+m], "train": labels[5+m:]}
        folder = output / f"split_{seed}"
        folder.mkdir(exist_ok=True)
        sizes = {}
        for part, chosen in parts.items():
            chosen = sorted(chosen)
            selection = set(chosen)
            rows = [row for row in examples if row["relation"] in selection]
            write_json(folder / f"{part}.json", rows)
            write_json(folder / f"{part}_labels.json", chosen)
            sizes[part] = dict(relations=len(chosen), examples=len(rows))
        write_json(folder / "manifest.json", dict(m=m, split_seed=seed, sizes=sizes))
    manifest = dict(source=SOURCE, checksums=HASHES, m=m, split_seeds=list(splits),
                    retained=len(examples), description_source="Definitions from TACRED label semantics",
                    original={key: dict(total=sum(value.values()), removed=value[EXCLUDED])
                              for key, value in counts.items()})
    write_json(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--m", type=int, choices=(5, 10, 15), required=True)
    cli.add_argument("--splits", type=int, nargs="+", default=SPLITS)
    options = cli.parse_args()
    print(json.dumps(prepare(options.raw, options.output, options.m, options.splits), indent=2))
