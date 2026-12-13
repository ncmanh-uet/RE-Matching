from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import data_process
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig
from evaluation import extract_relation_emb, evaluate
from cross_domain import DESCRIPTION_MODEL, load_split, read_json, write_json
from model import REMatchingModel
from transformers import get_linear_schedule_with_warmup
from error_analysis import FEWREL_M15_LOG, FEWREL_M15_SPLITS, build_split_records, update_error_log
from runtime import set_seed, ROOT, resolve_device, ordered_labels, validate_data, save_run, load_checkpoint


def evaluate_held_out(args, model, folder, vectors):
    rows, mapping = load_split(folder, 'test')
    dataset = data_process.FewRelDataset(args, 'test', rows, vectors, mapping)
    loader = DataLoader(dataset, batch_size=args.eval_batch_size,
                        collate_fn=data_process.create_mini_batch, shuffle=False)
    attrs = np.array([vectors[label] for label in ordered_labels(mapping)]).transpose(1, 0, 2)
    gold = np.array([mapping[row['relation']] for row in rows])
    precision, recall, f1 = evaluate(args, *extract_relation_emb(model, loader, 'test'), *attrs, gold)
    return dict(precision=precision, recall=recall, f1=f1, examples=len(rows), labels=ordered_labels(mapping))

def main():
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.06, help="Loss function: margin factor gamma")
    parser.add_argument("--alpha", type=float, default=0.33,
                        help="Similarity: balance entity and context weights in single sample")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5, help='training epochs')
    parser.add_argument("--lr", type=float, default=2e-6, help='learning rate')
    parser.add_argument("--num_negsample", type=int, default=7,
                        help='Number of negative cases for each positive case')
    parser.add_argument("--warm_up", type=float, default=0.1, help='warm_up rate')
    parser.add_argument("--unseen", type=int, default=15, help='Number of unseen class')
    parser.add_argument("--entity_way", type=str, choices=['tmp', 'keyword'], default='tmp',
                        help='Representation of the described entity')
    # file_path
    parser.add_argument("--dataset_path", type=str, default=str(ROOT / 'data'), help='where data stored')
    parser.add_argument("--dataset", type=str, default='fewrel', choices=['fewrel', 'wikizsl'],
                        help='original dataset')
    parser.add_argument("--rel2id_path", type=str, default=str(ROOT / 'data' / 'rel2id'))
    parser.add_argument("--rel_split_seed", type=str, default='ori')
    parser.add_argument("--relation_description", type=str,
                        default='relation_description_addsynonym_processed.json',
                        help='relation descriptions of manual design')
    # model and cuda config
    parser.add_argument("--visible_device", type=str, default='0', help='the device on which this model will run')
    parser.add_argument("--pretrained_model", type=str, default='bert-base-uncased', help='huggingface pretrained model')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0')
    parser.add_argument('--description_model', default=None)
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--eval_batch_size', type=int, default=32)
    parser.add_argument('--ckpt_dir', default=str(ROOT / 'ckpt'))
    parser.add_argument('--max_steps', type=int, default=None, help='Limit optimizer steps for smoke testing')
    prepared_mode = parser.add_mutually_exclusive_group()
    prepared_mode.add_argument('--cross-domain', help='Prepared cross-domain data directory; select checkpoints with FewRel dev')
    prepared_mode.add_argument('--prepared-split', type=Path, help='Re-TACRED split directory containing train/dev/test')
    parser.add_argument('--error-analysis', action='store_true', help='Analyze test predictions from each epoch')
    parser.add_argument('--error-output', help='Enable error analysis and write the combined JSONL to this path')
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.num_negsample < 0:
        parser.error('batch_size/epochs must be positive; num_negsample must be non-negative')
    if not 0 <= args.warm_up <= 1 or args.eval_batch_size < 1 or args.max_length < 8:
        parser.error('Invalid warm_up, eval_batch_size, or max_length')
    if args.max_steps is not None and args.max_steps < 1:
        parser.error('max_steps must be positive')
    args.error_analysis = args.error_analysis or args.error_output is not None
    if args.error_analysis:
        if (args.cross_domain or args.prepared_split or args.dataset != 'fewrel' or args.unseen != 15
                or args.rel_split_seed not in FEWREL_M15_SPLITS):
            parser.error('Error analysis supports FewRel m=15 with split ori, 40, 41, 42, or 43')
        if args.error_output is None:
            output_dir = ROOT / 'outputs'
            if args.max_steps is not None:
                output_dir /= 'smoke'
            args.error_output = str(output_dir / FEWREL_M15_LOG)
    # ckpt_save_path, dataset ,relation_description, rel2id path

    args.ckpt_save_path = os.path.join(args.ckpt_dir, f'{args.dataset}_split_{args.rel_split_seed}_unseen_{args.unseen}')

    args.dataset_file = os.path.join(args.dataset_path, args.dataset, f'{args.dataset}_dataset.json')
    args.relation_description_file = os.path.join(args.dataset_path, args.dataset, 'relation_description',
                                                  args.relation_description)
    args.rel2id_file = os.path.join(args.rel2id_path, f'{args.dataset}_rel2id',
                                    f'{args.dataset}_rel2id_{str(args.unseen)}_{args.rel_split_seed}.json')
    # cuda set
    os.environ['CUDA_VISIBLE_DEVICES'] = args.visible_device
    args.device = str(resolve_device(args.device))


    set_seed(args.seed)

    select_on_dev = bool(args.cross_domain or args.prepared_split)
    held_out_labels = []
    if select_on_dev:
        if args.prepared_split:
            seed_dir = args.prepared_split
            args.prepared_split = str(seed_dir)
            args.dataset = 'retacred'
            data_dir = seed_dir.parent
        else:
            data_dir = Path(args.cross_domain)
            seed_dir = data_dir / f'seed_{args.seed}'
        args.description_model = args.description_model or DESCRIPTION_MODEL
        args.dataset_file = str(seed_dir / 'train.json')
        args.dev_file = str(seed_dir / 'dev.json')
        args.relation_description_file = str(data_dir / 'relation_descriptions.json')
        args.ckpt_save_path = str(Path(args.ckpt_dir) / 'best_dev.pt')
        training_summary = Path(args.ckpt_dir) / 'training.json'
        training_summary.unlink(missing_ok=True)
        training_data, train_relation2idx = load_split(seed_dir, 'train')
        test_data, test_relation2idx = load_split(seed_dir, 'dev')
        expected_train = 39 - 5 - args.unseen if args.prepared_split else 75
        if (len(train_relation2idx) != expected_train or len(test_relation2idx) != 5
                or train_relation2idx.keys() & test_relation2idx.keys()):
            raise ValueError(f'Expected {expected_train} train and 5 disjoint dev relations')
        if args.prepared_split:
            held_out_labels = read_json(seed_dir / 'test_labels.json')
            all_labels = set(held_out_labels) | train_relation2idx.keys() | test_relation2idx.keys()
            if (args.unseen not in (5, 10, 15) or len(held_out_labels) != args.unseen
                    or len(all_labels) != 39 or 'no_relation' in all_labels):
                raise ValueError('Re-TACRED requires 39 positive labels and disjoint train/dev/test')
    else:
        with open(args.rel2id_file, 'r', encoding='utf-8') as r2id:
            relation2idx = json.load(r2id)
        train_relation2idx, test_relation2idx = relation2idx['train'], relation2idx['test']
        if args.error_analysis:
            raw_bytes = Path(args.dataset_file).read_bytes()
            dataset_sha256 = sha256(raw_bytes).hexdigest()
            raw_data = json.loads(raw_bytes.decode('utf-8'))
            del raw_bytes
        else:
            with open(args.dataset_file, 'r', encoding='utf-8') as d:
                raw_data = json.load(d)
        training_data = [row for row in raw_data if row['relation'] in train_relation2idx]
        test_sample_ids = [idx for idx, row in enumerate(raw_data) if row['relation'] in test_relation2idx]
        test_data = [raw_data[idx] for idx in test_sample_ids]

    print('ckpt_save_path:', args.ckpt_save_path)
    print('dataset_file_path : ', args.dataset_file)
    print('relation_description_file_path : ', args.relation_description_file)
    print('dev_file_path:' if select_on_dev else 'rel2id_file_path : ',
          args.dev_file if select_on_dev else args.rel2id_file)

    train_label, test_label = ordered_labels(train_relation2idx), ordered_labels(test_relation2idx)

    # load rel_description
    with open(args.relation_description_file, 'r', encoding='utf-8') as rd:
        relation_desc = json.load(rd)
        train_desc = [i for i in relation_desc if i['relation'] in train_label]
        test_desc = [i for i in relation_desc if i['relation'] in test_label]
        held_out_desc = [i for i in relation_desc if i['relation'] in held_out_labels]
    validate_data(args, training_data, test_data, train_desc, test_desc, train_label, test_label)
    if len(held_out_desc) != len(held_out_labels) or {row['relation'] for row in held_out_desc} != set(held_out_labels):
        raise ValueError('Missing or duplicate descriptions for held-out labels')

    # print info
    print(
        f'args_config: alpha:{args.alpha}, lr:{args.lr},seed:{args.seed},epochs:{args.epochs}')
    evaluation_split = 'dev' if select_on_dev else 'test'
    print(f'there are {len(test_label)} kinds of relation in {evaluation_split}.')
    print(f'the lengths of {evaluation_split} data is {len(test_data)} ')

    # load description
    train_rel2vec, test_rel2vec = data_process.generate_attribute(args, train_desc, test_desc + held_out_desc)

    # load model
    config = AutoConfig.from_pretrained(args.pretrained_model, num_labels=len(set(train_label)))
    if config.model_type != 'bert':
        raise ValueError('REMatchingModel requires a BERT backbone; use bert-base-uncased.')
    if args.max_length > config.max_position_embeddings:
        raise ValueError('max_length exceeds BERT positional embedding limit.')
    config.pretrained_model = args.pretrained_model
    config.margin = args.gamma
    config.alpha = args.alpha
    if any(vector.shape[-1] != config.hidden_size
           for vectors in list(train_rel2vec.values()) + list(test_rel2vec.values())
           for vector in vectors):
        raise ValueError('Description encoder dimension must match BERT hidden_size.')
    model = REMatchingModel.from_pretrained(args.pretrained_model, config=config)
    model = model.to(args.device)

    # multi gpus
    if args.device == 'cuda' and torch.cuda.device_count() > 1:
        print('let use {} GPUs'.format(torch.cuda.device_count()))
        model = torch.nn.DataParallel(model)

    trainset = data_process.FewRelDataset(args, 'train', training_data, train_rel2vec, train_relation2idx)
    trainloader = DataLoader(trainset, batch_size=args.batch_size, collate_fn=data_process.create_mini_batch, shuffle=True)

    # To evaluate the inference time
    test_batchsize = args.eval_batch_size

    testset = data_process.FewRelDataset(args, 'test', test_data, test_rel2vec, test_relation2idx,
                                        include_sample_indices=args.error_analysis)
    # Extra iterations of the test loader must not advance the training RNG.
    test_generator = torch.Generator().manual_seed(args.seed) if args.error_analysis or select_on_dev else None
    testloader = DataLoader(testset, batch_size=test_batchsize,
                            collate_fn=data_process.create_mini_batch, shuffle=False, generator=test_generator)

    train_y_attr, test_y_attr, test_y, test_y_e1, test_y_e2, train_y_e1, train_y_e2 = [], [], [], [], [], [], []

    for i, test in enumerate(test_data):
        label = int(test_relation2idx[test['relation']])
        test_y.append(label)

    for i in test_label:
        test_y_attr.append(test_rel2vec[i][0])
        test_y_e1.append(test_rel2vec[i][1])
        test_y_e2.append(test_rel2vec[i][2])

    for i in train_label:
        train_y_attr.append(train_rel2vec[i][0])
        train_y_e1.append(train_rel2vec[i][1])
        train_y_e2.append(train_rel2vec[i][2])

    train_y_attr, train_y_e1, train_y_e2 = np.array(train_y_attr), np.array(train_y_e1), np.array(train_y_e2)
    test_y, test_y_attr, test_y_e1, test_y_e2 = np.array(test_y), np.array(test_y_attr), np.array(test_y_e1), np.array(
        test_y_e2)

    # optimizer and scheduler
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    num_training_steps = len(trainloader) * args.epochs
    if args.max_steps is not None:
        num_training_steps = min(num_training_steps, args.max_steps)
    warmup_steps = int(num_training_steps * args.warm_up)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, num_training_steps)

    test_pt, test_rt, test_f1t = 0.0, 0.0, 0.0
    epoch_results = []
    best_dev = None
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        print(f'============== TRAIN ON THE {epoch + 1}-th EPOCH ==============')
        running_loss = 0.0
        classifier_loss = 0.0
        out_sentence_embs = None
        e1_hs = None
        e2_hs = None
        train_y = None
        for step, data in enumerate(trainloader):
            tokens_tensors, marked_e1, marked_e2, marked_head, marked_tail, \
            attention_mask, relation_emb, relation_head_emb, relation_tail_emb, labels_ids = [t.to(args.device) for t in data]
            optimizer.zero_grad()

            outputs, out_sentence_emb, e1_h, e2_h = model(input_ids=tokens_tensors,
                                                          attention_mask=attention_mask,
                                                          e1_mask=marked_e1,
                                                          e2_mask=marked_e2,
                                                          marked_head=marked_head,
                                                          marked_tail=marked_tail,
                                                          input_relation_emb=relation_emb,
                                                          input_relation_head_emb=relation_head_emb,
                                                          input_relation_tail_emb=relation_tail_emb,
                                                          labels=labels_ids,
                                                          num_neg_sample=args.num_negsample
                                                          )

            loss = outputs[0].sum()
            loss = loss / tokens_tensors.size(0)
            rev_loss = outputs[1].mean()
            total_loss = loss + rev_loss
            if not torch.isfinite(total_loss):
                raise FloatingPointError(f'Non-finite training loss at epoch {epoch + 1}, step {step}')
            total_loss.backward()
            optimizer.step()
            scheduler.step()
            global_step += 1

            running_loss += loss.item()
            classifier_loss += rev_loss.item()
            if step % 100 == 0:
                print(f'[step {step}]' + '=' * (step // 100))
                print('running_loss:{}'.format(running_loss / (step + 1)))
                print('classifier_loss:{}'.format(classifier_loss / (step + 1)))

            if global_step >= num_training_steps:
                break

        final_epoch = epoch == args.epochs - 1 or global_step >= num_training_steps
        if select_on_dev or args.error_analysis or final_epoch:
            print(f'============== EVALUATION ON {evaluation_split.title()} DATA ==============')
            embedded = extract_relation_emb(model, testloader, 'test', return_sample_metadata=args.error_analysis)
            preds, e1_hs, e2_hs = embedded[:3]
            if args.error_analysis:
                sample_indices, gold_labels = embedded[3:]
                if sample_indices != list(range(len(test_data))) or gold_labels != test_y.tolist():
                    raise ValueError(f'Test sample order or gold labels changed at epoch {epoch + 1}')
            result = evaluate(args, preds, e1_hs, e2_hs, test_y_attr, test_y_e1, test_y_e2, test_y,
                              return_predictions=args.error_analysis)
            test_pt, test_rt, test_f1t = result[:3]
            if select_on_dev:
                dev = dict(epoch=epoch + 1, precision=test_pt, recall=test_rt, f1=test_f1t)
                epoch_results.append(dev)
                print(f'[dev epoch {epoch + 1}] precision: {test_pt:.4f}, recall: {test_rt:.4f}, f1: {test_f1t:.4f}')
                if best_dev is None or dev['f1'] > best_dev['f1']:
                    best_dev = dev
                    save_run(args, model, args.ckpt_save_path)
            if args.error_analysis:
                epoch_results.append(dict(epoch=epoch + 1, precision=test_pt, recall=test_rt,
                                          f1=test_f1t, predictions=result[3].tolist()))
                print(f'[test epoch {epoch + 1}] precision: {test_pt:.4f}, recall: {test_rt:.4f}, f1: {test_f1t:.4f}')
        if final_epoch:
            if select_on_dev:
                break
            checkpoint = args.ckpt_save_path + f'_f1_{test_f1t}'
            save_run(args, model, checkpoint)
            if args.error_analysis:
                records = build_split_records(args.rel_split_seed, args.seed, dataset_sha256, Path(checkpoint).name,
                                              test_label, test_data, test_sample_ids, epoch_results)
                update_error_log(args.error_output, records)
                print(f'[error analysis] {args.error_output}')
            break
        print("* " * 20)
    if select_on_dev:
        summary = dict(seed=args.seed, global_steps=global_step, best_dev=best_dev,
                       dev_by_epoch=epoch_results, checkpoint='best_dev.pt')
        print(f"[dev] Best epoch {best_dev['epoch']}, F1 {best_dev['f1']:.4f}, checkpoint {args.ckpt_save_path}")
        if args.prepared_split:
            core = model.module if isinstance(model, torch.nn.DataParallel) else model
            load_checkpoint(core, args.ckpt_save_path)
            summary['test'] = evaluate_held_out(args, model, seed_dir, test_rel2vec)
            result = summary['test']
            print(f"[test] final precision: {result['precision']:.4f}, recall: {result['recall']:.4f}, "
                  f"f1 score: {result['f1']:.4f}")
        write_json(training_summary, summary)
    else:
        print(f'[test] final precision: {test_pt:.4f}, recall: {test_rt:.4f}, f1 score: {test_f1t:.4f}')


if __name__ == "__main__":
    main()
