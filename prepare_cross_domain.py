"""Prepare FewRel train/dev and NYT/PubMed test files in the G-NSR layout."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44, 45, 46)
TEST_SIZES = {'nyt': (2, 5, 10, 15, 25), 'pubmed': (2, 5, 8, 10)}
DESCRIPTION_FILE = 'relation_descriptions.json'

# NYT definitions supplement the FewRel/Wiki-ZSL descriptions shipped with RE-Matching.
# PubMed definitions follow the head/tail orientation in the released FewRel file.
EXTRA_DESCRIPTIONS = {
    'P1441': ('The entity appears in the work.', 'character, person or place', 'creative work'),
    'P171': ('The taxon belongs directly to this parent taxon.', 'taxon', 'parent taxon'),
    'P172': ('The person belongs to this ethnic group.', 'person', 'ethnic group'),
    'P344': ('The work credits this person as director of photography.', 'film or television work', 'cinematographer'),
    'P414': ('The company trades on this stock exchange.', 'company', 'stock exchange'),
    'P509': ('The person died from this cause.', 'deceased person', 'cause of death'),
    'P749': ('The organization is a subordinate unit of this parent organization.', 'organization', 'parent organization'),
    'biological_process_involves_gene_product': ('The gene product participates in the biological process.', 'gene product', 'biological process'),
    'inheritance_type_of': ('The disorder follows the specified inheritance pattern.', 'disorder', 'inheritance pattern'),
    'is_normal_tissue_origin_of_disease': ('The disease originates from this normal tissue.', 'disease', 'normal tissue'),
    'ingredient_of': ('The product contains the stated ingredient.', 'product or formulation', 'ingredient'),
    'is_primary_anatomic_site_of_disease': ('The disease primarily arises at this anatomical site.', 'disease', 'anatomical site'),
    'gene_found_in_organism': ('The organism is the species in which this gene is found.', 'organism', 'gene'),
    'occurs_in': ('This population, location or context is where the condition or process occurs.', 'population, location or context', 'condition or process'),
    'causative_agent_of': ('This condition is attributed to the stated causative agent.', 'condition', 'causative agent'),
    'classified_as': ('The second concept falls within this broader category.', 'category', 'classified concept'),
    'gene_plays_role_in_process': ('The process involves a functional role for the specified gene.', 'biological process', 'gene'),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')


def raw_span(entity):
    first = entity[2][0]
    return [min(first), max(first) + 1]


def prepare(data_dir, output, seeds):
    fewrel_path = data_dir / 'fewrel/fewrel_dataset.json'
    source_paths = {'fewrel': fewrel_path, **{name: data_dir / f'val_{name}.json' for name in TEST_SIZES}}
    source_desc = 'relation_description_addsynonym_processed.json'
    descriptions = {row['relation']: row for domain in ('wikizsl', 'fewrel')
                    for row in read_json(data_dir / domain / 'relation_description' / source_desc)}
    for label, (definition, head, tail) in EXTRA_DESCRIPTIONS.items():
        descriptions.setdefault(label, dict(relation=label, description=definition.split(), h=[head], t=[tail]))

    domains = {'fewrel': defaultdict(list)}
    for row in read_json(fewrel_path):
        domains['fewrel'][row['relation']].append(dict(sentence=row['token'], head=row['h']['pos'],
                                                      tail=row['t']['pos'], relation=row['relation']))
    for domain in TEST_SIZES:
        domains[domain] = {label: [dict(sentence=r['tokens'], head=raw_span(r['h']), tail=raw_span(r['t']), relation=label)
                                   for r in rows] for label, rows in read_json(source_paths[domain]).items()}

    fewrel = set(domains['fewrel'])
    nyt_overlap = set(domains['nyt']) & fewrel
    if ((len(fewrel), len(domains['nyt']), len(domains['pubmed']), len(nyt_overlap)) != (80, 25, 10, 8)
            or set(domains['pubmed']) & fewrel):
        raise ValueError('Expected FewRel/NYT/PubMed label counts 80/25/10, eight NYT overlaps and no PubMed overlap')
    labels = set().union(*(rows.keys() for rows in domains.values()))
    if labels - descriptions.keys():
        raise ValueError(f'Missing relation descriptions: {sorted(labels - descriptions.keys())}')
    for domain, counts in domains.items():
        expected_rows = 700 if domain == 'fewrel' else 100
        for label, rows in counts.items():
            if len(rows) != expected_rows or any(not 0 <= start < end <= len(row['sentence'])
                    for row in rows for start, end in (row['head'], row['tail'])):
                raise ValueError(f'Unexpected sample count or entity span for {domain}/{label}')

    def write_split(folder, name, domain, relations):
        write_json(folder / f'{name}_labels.json', relations)
        write_json(folder / f'{name}.json', [row for label in relations for row in domains[domain][label]])

    write_json(output / DESCRIPTION_FILE, [descriptions[label] for label in sorted(labels)])
    for seed in seeds:
        folder = output / f'seed_{seed}'
        dev = sorted(random.Random(seed).sample(sorted(fewrel), 5))
        write_split(folder, 'train', 'fewrel', sorted(fewrel - set(dev)))
        write_split(folder, 'dev', 'fewrel', dev)
        for domain, sizes in TEST_SIZES.items():
            all_labels = sorted(domains[domain])
            unseen = sorted(set(all_labels) - fewrel)
            random.Random(f'{seed}:{domain}').shuffle(unseen)
            for size in sizes:
                chosen = all_labels if size == len(all_labels) else sorted(unseen[:size])
                if len(chosen) != size:
                    raise ValueError(f'Insufficient unseen relations for {domain} m={size}')
                write_split(folder / domain / f'm{size}', 'test', domain, chosen)
    source_paths['descriptions'] = output / DESCRIPTION_FILE
    fingerprints = {}
    for name, path in source_paths.items():
        with path.open('rb') as handle:
            fingerprints[name] = file_digest(handle, 'sha256').hexdigest()
    write_json(output / 'manifest.json', dict(seeds=list(seeds), test_sizes=TEST_SIZES, fewrel_relations=80,
                                               nyt_fewrel_overlap=sorted(nyt_overlap), source_sha256=fingerprints))
    print(f'Prepared {len(seeds)} seeds in {output}')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'Datasets/cross_domain')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('--seeds must be unique')
    prepare(args.data_dir, args.output, args.seeds)
