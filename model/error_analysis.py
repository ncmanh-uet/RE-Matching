"""Epoch prediction analysis for the five FewRel m=15 relation splits."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


FEWREL_M15_SPLITS = ('ori', '40', '41', '42', '43')
FEWREL_M15_LOG = 're_matching_fewrel_m15.jsonl'
METRICS = ('precision', 'recall', 'f1')
LOG_FIELDS = dict(dataset='fewrel', num_unseen_labels='unseen_15', ablation='none',
                  confused_pairs_all_epochs_prediction_source='best_epoch')


def _relation_stats(total, wrong_all, wrong_best):
    return dict(total_samples=total,
                wrong_all_epochs_count=wrong_all, wrong_all_epochs_rate=wrong_all / total if total else 0.0,
                wrong_best_epoch_count=wrong_best, wrong_best_epoch_rate=wrong_best / total if total else 0.0)


def _confusion_pairs(counts):
    return [dict(gold_relation=gold, pred_relation=pred, count=count)
            for (gold, pred), count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def _sample_text(row):
    words = row['token']
    head_start, head_end = row['h']['pos']
    tail_start, tail_end = row['t']['pos']
    marked = words.copy()
    markers = [(head_start, '[HEAD]'), (head_end, '[/HEAD]'),
               (tail_start, '[TAIL]'), (tail_end, '[/TAIL]')]
    # Insert backwards so markers at an adjacent boundary close before opening.
    for index, marker in sorted(markers, reverse=True):
        marked.insert(index, marker)
    return dict(sentence=' '.join(words), marked_sentence=' '.join(marked),
                head_entity=' '.join(words[head_start:head_end]), tail_entity=' '.join(words[tail_start:tail_end]))


def build_split_records(split, train_seed, dataset_sha256, checkpoint_name, relations, test_data, sample_ids, epochs):
    """Build a summary and one record for each test row missed in every epoch."""
    if ([row['epoch'] for row in epochs] != list(range(1, len(epochs) + 1)) or not epochs
            or len(sample_ids) != len(test_data) or len(set(sample_ids)) != len(test_data)):
        raise ValueError(f'Invalid epoch or sample indices for split {split}')
    for epoch in epochs:
        if (len(epoch['predictions']) != len(test_data)
                or any(not 0 <= index < len(relations) for index in epoch['predictions'])):
            raise ValueError(f'Invalid predictions for split {split}, epoch {epoch["epoch"]}')

    best = max(epochs, key=lambda row: row['f1'])
    last = epochs[-1]
    metadata = dict(dataset=LOG_FIELDS['dataset'], num_unseen_labels=LOG_FIELDS['num_unseen_labels'],
                    ablation=LOG_FIELDS['ablation'], seed=split, split=split, train_seed=train_seed)
    totals, wrong_all, wrong_best = Counter(), Counter(), Counter()
    pairs_all, pairs_best = Counter(), Counter()
    errors = []
    for index, (sample_id, row) in enumerate(zip(sample_ids, test_data, strict=True)):
        gold = row['relation']
        totals[gold] += 1
        pred_best = relations[best['predictions'][index]]
        if pred_best == gold:
            continue
        wrong_best[gold] += 1
        pairs_best[gold, pred_best] += 1
        by_epoch = {str(epoch['epoch']): relations[epoch['predictions'][index]] for epoch in epochs}
        if gold in by_epoch.values():
            continue
        wrong_all[gold] += 1
        pairs_all[gold, pred_best] += 1
        errors.append(dict(record_type='seed_error_sample', **metadata, sample_id=sample_id, sample_idx=index,
                           **_sample_text(row), gold_relation=gold, predictions_by_epoch=by_epoch,
                           pred_at_best_epoch=pred_best, consistent_wrong_prediction=len(set(by_epoch.values())) == 1))

    summary = dict(record_type='seed_summary', **metadata, dataset_sha256=dataset_sha256,
                   checkpoint_name=checkpoint_name, relations=relations, total_samples=len(test_data),
                   num_wrong_all_epochs=len(errors), num_wrong_best_epoch=wrong_best.total(),
                   best_epoch=best['epoch'], best_epoch_metrics={key: best[key] for key in METRICS},
                   last_epoch=last['epoch'], last_epoch_metrics={key: last[key] for key in METRICS},
                   epoch_metrics=[{key: row[key] for key in ('epoch', *METRICS)} for row in epochs],
                   confused_pairs_all_epochs_prediction_source=LOG_FIELDS['confused_pairs_all_epochs_prediction_source'],
                   confused_pairs_all_epochs=_confusion_pairs(pairs_all), confused_pairs_best_epoch=_confusion_pairs(pairs_best),
                   per_relation_stats={rel: _relation_stats(totals[rel], wrong_all[rel], wrong_best[rel])
                                       for rel in relations})
    return [summary, *errors]


def _aggregate(summaries, errors):
    totals, wrong_all, wrong_best = Counter(), Counter(), Counter()
    top_confused = defaultdict(list)
    occurrences = defaultdict(list)
    for summary in summaries:
        for relation, row in summary['per_relation_stats'].items():
            totals[relation] += row['total_samples']
            wrong_all[relation] += row['wrong_all_epochs_count']
            wrong_best[relation] += row['wrong_best_epoch_count']

    pairs_by_group = {}
    for suffix in ('all_epochs', 'best_epoch'):
        counts = Counter()
        splits = defaultdict(list)
        for summary in summaries:
            for row in summary[f'confused_pairs_{suffix}']:
                pair = (row['gold_relation'], row['pred_relation'])
                counts[pair] += row['count']
                splits[pair].append(summary['split'])
        pairs = _confusion_pairs(counts)
        for row in pairs:
            row['splits'] = splits[row['gold_relation'], row['pred_relation']]
            if suffix == 'all_epochs':
                top_confused[row['gold_relation']].append(dict(pred_relation=row['pred_relation'], count=row['count']))
        pairs_by_group[f'confused_relation_pairs_{suffix}'] = pairs

    per_relation = {rel: dict(_relation_stats(totals[rel], wrong_all[rel], wrong_best[rel]),
                              top_confused_with=top_confused[rel]) for rel in sorted(totals)}
    for error in errors:
        occurrences[error['sample_id']].append(error)
    repeated = []
    sample_fields = ('sample_id', 'sentence', 'marked_sentence', 'head_entity', 'tail_entity', 'gold_relation')
    occurrence_fields = ('split', 'train_seed', 'sample_idx', 'pred_at_best_epoch', 'predictions_by_epoch')
    for _, rows in sorted(occurrences.items()):
        num_splits = len({row['split'] for row in rows})
        if num_splits >= 2:
            repeated.append(dict({key: rows[0][key] for key in sample_fields}, num_splits=num_splits,
                                 occurrences=[{key: row[key] for key in occurrence_fields} for row in rows]))

    mean_metrics = {f'mean_{stage}_epoch_metrics': {
        metric: mean(row[f'{stage}_epoch_metrics'][metric] for row in summaries)
        for metric in METRICS} for stage in ('best', 'last')}
    completed_splits = [row['split'] for row in summaries]
    return dict(record_type='m_summary', **LOG_FIELDS, dataset_sha256=summaries[0]['dataset_sha256'],
                completed_splits=completed_splits, num_completed_splits=len(completed_splits),
                num_seeds=len(completed_splits), complete=len(completed_splits) == len(FEWREL_M15_SPLITS),
                **mean_metrics, **_relation_stats(totals.total(), wrong_all.total(), wrong_best.total()),
                total_hard_error_samples=len(errors), per_relation_stats=per_relation, **pairs_by_group,
                repeated_hard_errors_across_splits=repeated)


def _read_split_records(path, dataset_sha256):
    groups = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            if record['record_type'] == 'm_summary':
                continue
            split = record.get('split')
            if split not in FEWREL_M15_SPLITS:
                raise ValueError(f'Incompatible split record in {path}')
            if record['record_type'] == 'seed_summary' and split not in groups:
                if (record.get('dataset_sha256') != dataset_sha256 or record.get('dataset') != 'fewrel'
                        or record.get('num_unseen_labels') != 'unseen_15'):
                    raise ValueError(f'Use a different error log path for this dataset: {path}')
                groups[split] = [record]
            elif record['record_type'] == 'seed_error_sample' and split in groups:
                groups[split].append(record)
            else:
                raise ValueError(f'Invalid record order in {path}')
    for rows in groups.values():
        if len(rows) - 1 != rows[0]['num_wrong_all_epochs']:
            raise ValueError(f'Incomplete split record in {path}')
    return groups


def update_error_log(path, records):
    """Replace a completed split under a process lock and publish the new JSONL atomically."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = records[0]
    with path.with_name('.' + path.name + '.lock').open('a+b') as lock:
        # Closing the handle releases the lock on both platforms.
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        groups = _read_split_records(path, summary['dataset_sha256']) if path.exists() else {}
        groups[summary['split']] = records
        completed = [groups[split] for split in FEWREL_M15_SPLITS if split in groups]
        aggregate = _aggregate([rows[0] for rows in completed], [row for rows in completed for row in rows[1:]])
        temp_path = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
                temp_path = Path(stream.name)
                for rows in [*completed, [aggregate]]:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            temp_path.replace(path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
