"""Train each backbone/seed once and evaluate its best-dev checkpoint across domains."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
BACKBONES = {
    'bert': 'bert-base-uncased',
    'newsbert': 'uclanlp/newsbert',
    'biomedbert': 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext',
}
DESCRIPTION_MODEL = 'sentence-transformers/stsb-bert-base'
METRICS = ('precision', 'recall', 'f1')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as stream:
            temp = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_split(folder, name):
    labels = read_json(folder / f'{name}_labels.json')
    examples = read_json(folder / f'{name}.json')
    mapping = {label: index for index, label in enumerate(labels)}
    if len(labels) != len(mapping) or set(mapping) != {row['relation'] for row in examples}:
        raise ValueError(f'Labels do not match {folder / (name + ".json")}')
    rows = [dict(token=row['sentence'], h={'pos': row['head']}, t={'pos': row['tail']}, relation=row['relation'])
            for row in examples]
    return rows, mapping


def evaluate_checkpoint(data_dir, checkpoint, manifest, run):
    import numpy as np
    from torch.utils.data import DataLoader
    from transformers import AutoConfig
    from data_process import FewRelDataset, create_mini_batch, generate_attribute
    from evaluation import evaluate, extract_relation_emb
    from model import REMatchingModel
    from runtime import load_checkpoint, resolve_device

    args = Namespace(**read_json(checkpoint.with_name(checkpoint.name + '.json')))
    args.device = str(resolve_device(run['device']))
    folder = data_dir / f'seed_{args.seed}'
    train_labels = read_json(folder / 'train_labels.json')
    config = AutoConfig.from_pretrained(args.pretrained_model, num_labels=len(train_labels))
    config.margin, config.alpha = args.gamma, args.alpha
    model = REMatchingModel(config)
    load_checkpoint(model, checkpoint)
    model.to(args.device)

    descriptions = {row['relation']: row for row in read_json(data_dir / 'relation_descriptions.json')}
    largest = {domain: load_split(folder / domain / f'm{max(sizes)}', 'test')
               for domain, sizes in manifest['test_sizes'].items()}
    nyt_vectors, pubmed_vectors = generate_attribute(args, [descriptions[r] for r in largest['nyt'][1]],
                                                      [descriptions[r] for r in largest['pubmed'][1]])
    rows, demos = [], {}
    for domain, vectors in [('nyt', nyt_vectors), ('pubmed', pubmed_vectors)]:
        samples, all_labels = largest[domain]
        dataset = FewRelDataset(args, 'test', samples, vectors, all_labels)
        loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=create_mini_batch)
        all_embeddings = extract_relation_emb(model, loader, 'test')
        for size in manifest['test_sizes'][domain]:
            candidates = read_json(folder / domain / f'm{size}' / 'test_labels.json')
            indices = [i for i, sample in enumerate(samples) if sample['relation'] in candidates]
            if (len(candidates) != size or len(set(candidates)) != size
                    or {samples[i]['relation'] for i in indices} != set(candidates)
                    or (domain == 'nyt' and size != 25 and set(candidates) & set(train_labels))):
                raise ValueError(f'Invalid candidates for {domain} m={size}')
            mapping = {label: i for i, label in enumerate(candidates)}
            golds = [mapping[samples[i]['relation']] for i in indices]
            attributes = np.array([vectors[label] for label in candidates]).transpose(1, 0, 2)
            metrics = evaluate(args, *(emb[indices] for emb in all_embeddings), *attributes, golds,
                               return_predictions=size == 5)
            row = dict(backbone=run['backbone'], model=args.pretrained_model, seed=args.seed, domain=domain, m=size,
                       sample_count=len(indices), train_overlap=len(set(candidates) & set(train_labels)),
                       **dict(zip(METRICS, metrics[:3], strict=True)))
            rows.append(row)
            print(f"[test] {domain} m={size} P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f}", flush=True)
            if size == 5:
                sample = samples[indices[0]]
                demos[domain] = dict(sentence=sample['token'], head=sample['h']['pos'], tail=sample['t']['pos'],
                                     candidates=candidates, gold=sample['relation'], prediction=candidates[metrics[3][0]])
    write_json(checkpoint.parent / 'demo_m5.json', dict(checkpoint=checkpoint.name, seed=args.seed, domains=demos))
    return rows


def export_results(output, manifest):
    records = [row for path in sorted(output.glob('*/seed_*/test_results.json')) for row in read_json(path)]
    if not records:
        return
    groups = defaultdict(list)
    for row in records:
        groups[row['backbone'], row['domain'], row['m']].append(row)
    summary = []
    for (backbone, domain, size), group in sorted(groups.items()):
        row = dict(backbone=backbone, domain=domain, m=size, completed_seeds=len(group),
                   expected_seeds=len(manifest['seeds']))
        for metric in METRICS:
            values = [r[metric] for r in group]
            row[f'{metric}_mean'] = mean(values)
            row[f'{metric}_std'] = stdev(values) if len(values) > 1 else None
        summary.append(row)
    for name, rows in [('results.csv', records), ('summary.csv', summary)]:
        with (output / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'Datasets/cross_domain')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--backbones', nargs='+', default=list(BACKBONES), help='bert, newsbert, biomedbert or a BERT model path')
    parser.add_argument('--seeds', type=int, nargs='+', help='Defaults to the seeds in the prepared data')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--visible-device', default='0')
    parser.add_argument('--description-model', default=DESCRIPTION_MODEL)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--eval-batch-size', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--max-steps', type=int)
    args = parser.parse_args()
    args.data = args.data.resolve()
    output = (args.output or ROOT / 'outputs' / ('cross_domain_smoke' if args.max_steps else 'cross_domain')).resolve()
    manifest_path = args.data / 'manifest.json'
    manifest = read_json(manifest_path)
    data_id = sha256(manifest_path.read_bytes()).hexdigest()
    seeds = args.seeds or manifest['seeds']
    if not set(seeds) <= set(manifest['seeds']):
        parser.error('--seeds must be in the prepared manifest')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.visible_device
    from runtime import resolve_device
    device = str(resolve_device(args.device))

    output_manifest = output / 'data_manifest.json'
    if output_manifest.exists() and read_json(output_manifest) != manifest:
        parser.error('Use a different --output for a different data manifest')
    write_json(output_manifest, manifest)
    for backbone in dict.fromkeys(args.backbones):
        model = BACKBONES.get(backbone, backbone)
        key = backbone if backbone in BACKBONES else f'custom-{sha256(model.encode()).hexdigest()[:12]}'
        for seed in dict.fromkeys(seeds):
            run_dir = output / key / f'seed_{seed}'
            training = dict(seed=seed, pretrained_model=model, description_model=args.description_model,
                            batch_size=args.batch_size, eval_batch_size=args.eval_batch_size, epochs=args.epochs,
                            max_length=args.max_length, visible_device=args.visible_device, device=device)
            if args.max_steps is not None:
                training['max_steps'] = args.max_steps
            run = dict(backbone=key, data_sha256=data_id, **training)
            config_path = run_dir / 'run_config.json'
            if config_path.exists() and read_json(config_path) != run:
                parser.error(f'Run config changed for {run_dir}; choose a different --output')
            write_json(config_path, run)
            checkpoint = run_dir / 'best_dev.pt'
            complete = checkpoint.is_file() and (run_dir / 'best_dev.pt.json').is_file() and (run_dir / 'training.json').is_file()
            print(f'[{key} seed={seed}] {"Reusing checkpoint" if complete else "Training"}', flush=True)
            if not complete:
                command = [sys.executable, '-u', str(ROOT / 'model/train.py'), '--cross-domain', str(args.data),
                           '--ckpt_dir', str(run_dir)]
                for name, value in training.items():
                    command.extend(['--' + name, str(value)])
                with (run_dir / 'train.log').open('w', encoding='utf-8') as log, subprocess.Popen(
                        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace') as process:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    if process.wait():
                        raise RuntimeError(f'Training failed. See {run_dir / "train.log"}')
            results = run_dir / 'test_results.json'
            if not complete or not results.is_file():
                write_json(results, evaluate_checkpoint(args.data, checkpoint, manifest, run))
            export_results(output, manifest)


if __name__ == '__main__':
    main()
