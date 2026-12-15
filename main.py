import argparse
import json
import math
import os
import random
import shutil
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from prefetch_generator import BackgroundGenerator
from torch.utils.data import DataLoader

import models
from configs import CLIP_VIT_B16_PATH, DATASETS
from utils import (
    KLLoss,
    MetricLogger,
    SmoothedValue,
    gen_label,
    get_masked_sample,
    load_model,
    load_word_index_mapping,
    save_model,
    text_prompt,
)
from video_dataset import VideoDataset


class DataLoaderX(DataLoader):
    """DataLoader wrapper with asynchronous background prefetching."""

    def __iter__(self):
        return BackgroundGenerator(super().__iter__())


def parse_args():
    parser = argparse.ArgumentParser(description='DTA-CLIP Training and Evaluation')

    # Model and optimization
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--eval_batch_size', type=int, default=2)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--blr', type=float, default=1e-3, help='Base learning rate')
    parser.add_argument('--lr', type=float, default=None, help='Absolute learning rate (overrides blr)')
    parser.add_argument('--head_lr_mult', type=float, default=2.0, help='LR multiplier for closed-set heads')
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--label_smoothing', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--warmup_epochs', type=int, default=3)

    # Checkpointing and evaluation
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--save_freq', type=int, default=1)
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--eval_freq', type=int, default=1)
    parser.add_argument('--auto_resume', action='store_true')
    parser.add_argument('--auto_remove', action='store_true')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--pretrain', type=str, default=None)

    # Dataset and raw-label text inputs
    parser.add_argument('--dataset', type=str, required=True, choices=DATASETS.keys())
    parser.add_argument('--label_csv', type=str, required=True, help='Raw category label / template CSV')
    parser.add_argument('--mlm_label', type=str, required=True, help='Word-index vocabulary for MLM')
    parser.add_argument('--data_root_train', type=str, default='')
    parser.add_argument('--data_root_val', type=str, default='')
    parser.add_argument('--train_list', type=str, default=None, help='Optional override for training split list')
    parser.add_argument('--val_list', type=str, default=None, help='Optional override for validation split list')
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--spatial_size', type=int, default=224)
    parser.add_argument('--num_frames', type=int, default=8)
    parser.add_argument('--sampling_rate', type=int, default=0)
    parser.add_argument('--num_spatial_views', type=int, default=1)
    parser.add_argument('--num_temporal_views', type=int, default=1)
    parser.add_argument('--auto_augment', type=str, default=None)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument(
        '--resize_type',
        type=str,
        default='random_resized_crop',
        choices=['random_resized_crop', 'random_short_side_scale_jitter'],
    )
    parser.add_argument('--scale_range', type=float, nargs=2, default=[0.08, 1.0])

    # DTA-CLIP architecture and decoupled optimization hyperparameters
    parser.add_argument('--num_queries', type=int, default=8, help='SATD entity query count M')
    parser.add_argument('--satd_layers', type=int, default=2, help='SATD decoder depth L')
    parser.add_argument('--sape_type', type=str, default='sincos', choices=['sincos', 'learnable'], help='SAPE encoding type')
    parser.add_argument('--use_tcq', action='store_true', help='Enable Text-Conditioned Queries (TCQ)')
    parser.add_argument('--use_mdb', action='store_true', help='Enable Motion Difference Branch (MDB)')
    parser.add_argument('--use_fgc', action='store_true', help='Enable Fine-Grained Contrastive (FGC) routing')
    parser.add_argument('--alpha', type=float, default=0.3, help='Temporal boundary gradient scaling factor (alpha)')
    parser.add_argument('--alpha_s', type=float, default=None, help='Spatial head gradient scaling factor (alpha_s; defaults to alpha)')
    parser.add_argument('--alpha_c', type=float, default=0.1, help='Open-world FGC gradient scaling factor (alpha_c)')
    parser.add_argument('--lambda_mlm', type=float, default=0.5, help='MLM loss weight (lambda_1)')
    parser.add_argument('--lambda_distill', type=float, default=2.0, help='Cosine feature distillation weight (lambda_2)')

    args = parser.parse_args()
    args.distributed = False
    return args


def build_optimizer(model, args):
    """Build AdamW optimizer with parameter-group weight decay and text-adapter LR scaling."""
    params_base_decay, params_base_no_decay = [], []
    params_dta_decay, params_dta_no_decay = [], []
    params_head_decay, params_head_no_decay = [], []
    params_text_adapter = []

    dta_keywords = ('satd', 'sape', 'tcq', 'mdb', 'fgc', 't_adapt', 'gamma_')
    head_keywords = ('head_spatial', 'head_temporal')

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        no_decay = ('.bias' in name) or ('LayerNorm' in name) or ('ln_' in name) or ('gamma_' in name)
        is_head = any(k in name for k in head_keywords)
        is_dta = any(k in name for k in dta_keywords) and not is_head

        # Apply conservative 0.25x LR to text encoder adapters (layers 0-11), excluding the MLM fusion layer (12)
        is_text_adapter = False
        if name.startswith('transformer.resblocks.') and 'adapter' in name:
            parts = name.split('.')
            if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) < 12:
                is_text_adapter = True

        if is_text_adapter:
            params_text_adapter.append(param)
        elif is_head:
            (params_head_no_decay if no_decay else params_head_decay).append(param)
        elif is_dta:
            (params_dta_no_decay if no_decay else params_dta_decay).append(param)
        else:
            (params_base_no_decay if no_decay else params_base_decay).append(param)

    return torch.optim.AdamW([
        {'params': params_base_decay, 'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': params_base_no_decay, 'lr': args.lr, 'weight_decay': 0.0},
        {'params': params_dta_decay, 'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': params_dta_no_decay, 'lr': args.lr, 'weight_decay': 0.0},
        {'params': params_head_decay, 'lr': args.lr * args.head_lr_mult, 'weight_decay': args.weight_decay},
        {'params': params_head_no_decay, 'lr': args.lr * args.head_lr_mult, 'weight_decay': 0.0},
        {'params': params_text_adapter, 'lr': args.lr * 0.25, 'weight_decay': args.weight_decay},
    ])


def move_state_to_device(optimizer, loss_scaler, device):
    """Ensure resumed optimizer and AMP scaler states reside on the active device."""
    if loss_scaler is not None:
        if getattr(loss_scaler, '_scale', None) is not None:
            loss_scaler._scale = loss_scaler._scale.to(device)
        if getattr(loss_scaler, '_grow_tracker', None) is not None:
            loss_scaler._grow_tracker = loss_scaler._grow_tracker.to(device)
    if optimizer is not None:
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)


@torch.no_grad()
def extract_text_bank(model, text_dict, num_aug, device):
    """Encode raw category templates into an L2-normalized category feature bank W_text."""
    was_training = model.training
    model.eval()
    feats = []
    with torch.amp.autocast('cuda'):
        for aug_idx in range(num_aug):
            text_inputs = text_dict[aug_idx].to(device, non_blocking=True)
            feat, _ = model.encode_text(text_inputs)
            feats.append(F.normalize(feat, dim=-1))
    text_bank = F.normalize(torch.stack(feats).mean(dim=0), dim=-1)
    if was_training:
        model.train()
    return text_bank


@torch.no_grad()
def evaluate(model, dataloader_val, text_dict, num_aug, use_tcq, device, log_stats=None):
    """Evaluate closed-set (dual-head) and open-world (contrastive) Top-1/Top-5 accuracies."""
    metric_logger = MetricLogger(delimiter='    ')
    model.eval()

    text_features = extract_text_bank(model, text_dict, num_aug, device)
    if use_tcq:
        model.visual.text_bank = text_features.float().detach()

    for data, labels in metric_logger.log_every(dataloader_val, 10, 'Test:'):
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bsz, num_views = data.size(0), data.size(1)

        with torch.amp.autocast('cuda'):
            z_contrast, _, logits_closed = model.encode_image(data.flatten(0, 1))

        # Closed-set dual-head prediction
        scores_closed = logits_closed.softmax(dim=-1).view(bsz, num_views, -1).mean(dim=1)
        acc1_closed = (scores_closed.topk(1, dim=1)[1] == labels.view(-1, 1)).sum(dim=-1).float().mean().item() * 100
        acc5_closed = (scores_closed.topk(5, dim=1)[1] == labels.view(-1, 1)).sum(dim=-1).float().mean().item() * 100

        # Open-world contrastive prediction
        z_norm = F.normalize(z_contrast, dim=-1)
        similarity = (100.0 * z_norm @ text_features.T).softmax(dim=-1).view(bsz, num_views, -1).mean(dim=1)
        acc1_open = (similarity.topk(1, dim=1)[1] == labels.view(-1, 1)).sum(dim=-1).float().mean().item() * 100
        acc5_open = (similarity.topk(5, dim=1)[1] == labels.view(-1, 1)).sum(dim=-1).float().mean().item() * 100

        metric_logger.meters['acc1'].update(acc1_open, n=bsz)
        metric_logger.meters['acc5'].update(acc5_open, n=bsz)
        metric_logger.meters['acc1_closed'].update(acc1_closed, n=bsz)
        metric_logger.meters['acc5_closed'].update(acc5_closed, n=bsz)

    print(
        f"* Acc@1 {metric_logger.acc1.global_avg:.3f} Acc@5 {metric_logger.acc5.global_avg:.3f} "
        f"|| AccClosed@1 {metric_logger.acc1_closed.global_avg:.3f} "
        f"AccClosed@5 {metric_logger.acc5_closed.global_avg:.3f}"
    )

    if log_stats is not None:
        log_stats.update({'val_' + k: m.global_avg for k, m in metric_logger.meters.items()})


def main():
    args = parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'{args}'.replace(', ', ',\n'))

    # Load raw category label prompts and MLM vocabulary
    _, num_aug, text_dict, classes_dict = text_prompt(args.label_csv, args.mlm_label)
    mlm_label_dict = load_word_index_mapping(args.mlm_label)
    mlm_head_len = len(mlm_label_dict)

    target_classes = [''] * len(classes_dict)
    for class_id, class_name in classes_dict.items():
        target_classes[int(class_id)] = str(class_name).replace('_', ' ')

    # Build DTA-CLIP configuration (ViT-B/16 patch grid: spatial_size // 16)
    num_spatial_tokens = (args.spatial_size // 16) ** 2
    dta_config = {
        'num_queries': args.num_queries,
        'satd_layers': args.satd_layers,
        'num_frames': args.num_frames,
        'num_spatial_tokens': num_spatial_tokens,
        'sape_type': args.sape_type,
        'use_tcq': args.use_tcq,
        'use_mdb': args.use_mdb,
        'use_fgc': args.use_fgc,
        'alpha': args.alpha,
        'alpha_s': args.alpha_s if args.alpha_s is not None else args.alpha,
        'alpha_c': args.alpha_c,
        'text_dim': 512,
    }

    print('Creating DTA-CLIP model...')
    model = models_adapter.__dict__[args.model](
        num_classes=DATASETS[args.dataset]['NUM_CLASSES'],
        num_frames=args.num_frames,
        mlm_head_len=mlm_head_len,
        dta_config=dta_config,
    ).to(device).train()

    # Load unmodified frozen CLIP encoder as cosine distillation anchor (discarded at inference)
    frozen_clip = None
    if args.lambda_distill > 0 and not args.eval_only:
        print('Loading frozen CLIP anchor for cosine feature distillation...')
        frozen_clip = models_adapter.__dict__[args.model](
            num_classes=DATASETS[args.dataset]['NUM_CLASSES'],
            num_frames=args.num_frames,
            mlm_head_len=mlm_head_len,
            dta_config=None,
        ).to(device).eval()
        frozen_ckpt = torch.jit.load(CLIP_VIT_B16_PATH, map_location='cpu')
        frozen_clip.load_state_dict(frozen_ckpt.state_dict(), strict=False)
        for p in frozen_clip.parameters():
            p.requires_grad = False

    # Freeze pre-trained CLIP backbone; train only adapters, SATD, MDB, FGC, and heads
    trainable_keywords = (
        'adapter', 'satd', 'sape', 'tcq', 'mdb', 'fgc',
        't_adapt', 'head_spatial', 'head_temporal', 'gamma_',
    )
    for name, param in model.named_parameters():
        if any(k in name for k in trainable_keywords):
            param.requires_grad = True
            param.data = param.data.float()
        else:
            param.requires_grad = False

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n_trainable} ({n_trainable / 1e6:.2f} M)')

    ema_model = deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False
    ema_decay = 0.9995

    # Build datasets and dataloaders
    train_list = args.train_list or DATASETS[args.dataset]['TRAIN_LIST']
    val_list = args.val_list or DATASETS[args.dataset]['VAL_LIST']

    if not args.eval_only:
        dataset_train = VideoDataset(
            list_path=train_list,
            data_root=args.data_root_train,
            random_sample=True,
            mirror=args.mirror,
            spatial_size=args.spatial_size,
            auto_augment=args.auto_augment,
            num_frames=args.num_frames,
            sampling_rate=args.sampling_rate,
            resize_type=args.resize_type,
            scale_range=args.scale_range,
        )
        dataloader_train = DataLoaderX(
            dataset_train,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=False,
        )

    dataset_val = VideoDataset(
        list_path=val_list,
        data_root=args.data_root_val,
        random_sample=False,
        spatial_size=args.spatial_size,
        num_frames=args.num_frames,
        sampling_rate=args.sampling_rate,
        num_spatial_views=args.num_spatial_views,
        num_temporal_views=args.num_temporal_views,
    )
    dataloader_val = DataLoaderX(
        dataset_val,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if args.save_dir is not None and not args.eval_only:
        os.makedirs(args.save_dir, exist_ok=True)
        for fname in ('models_adapter.py', 'utils.py', 'main.py'):
            if os.path.exists(fname):
                shutil.copy(fname, args.save_dir)

    if args.eval_only:
        optimizer, loss_scaler, lr_sched = None, None, None
    else:
        if args.lr is None:
            effective_batch_size = args.batch_size * args.accumulation_steps
            args.lr = args.blr * effective_batch_size / 256.0
            print(f'Effective LR: {args.lr:.6g} (base_lr={args.blr}, effective_batch={effective_batch_size})')

        optimizer = build_optimizer(model, args)
        loss_scaler = torch.amp.GradScaler('cuda')

        def lr_lambda(step):
            steps_per_epoch = len(dataloader_train) / args.accumulation_steps
            epoch = step / steps_per_epoch
            if epoch < args.warmup_epochs:
                return (epoch + 1e-5) / args.warmup_epochs
            progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs) * math.pi
            return 0.5 * (1.0 + math.cos(progress))

        lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = load_model(args, model, optimizer, lr_sched, loss_scaler)
    move_state_to_device(optimizer, loss_scaler, device)
    ema_model.load_state_dict(model.state_dict())

    if args.eval_only:
        evaluate(ema_model, dataloader_val, text_dict, num_aug, args.use_tcq, device)
        return

    loss_img = KLLoss()
    loss_txt = KLLoss()

    # Recover best historical accuracy if resuming
    max_accuracy = 0.0
    if args.save_dir is not None:
        log_path = os.path.join(args.save_dir, 'log.txt')
        if os.path.exists(log_path):
            with open(log_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        record = json.loads(line.strip())
                        acc = record.get('val_acc1_closed', record.get('val_acc1', 0.0))
                        max_accuracy = max(max_accuracy, acc)
                    except json.JSONDecodeError:
                        continue

    for epoch in range(start_epoch, args.epochs):
        metric_logger = MetricLogger(delimiter='    ')
        metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
        model.train()
        optimizer.zero_grad()

        if args.use_tcq:
            model.visual.text_bank = extract_text_bank(model, text_dict, num_aug, device).float().detach()

        for step, (data, labels) in enumerate(metric_logger.log_every(dataloader_train, args.print_freq, f'Epoch: [{epoch}]')):
            data = data.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Sample raw category prompts for contrastive alignment
            text_ids = np.random.randint(num_aug, size=len(labels))
            batch_texts = torch.stack([text_dict[j][i, :] for i, j in zip(labels, text_ids)]).long().to(device, non_blocking=True)
            text_inputs_all = text_dict[random.randint(0, num_aug - 1)].to(device, non_blocking=True)

            with torch.amp.autocast('cuda'):
                logits_per_image, logits_per_text, z_contrast, u_mlm, logits_closed = model(data, batch_texts)

                # Closed-set cross-entropy loss (L_CE)
                loss_ce = F.cross_entropy(logits_closed, labels, label_smoothing=args.label_smoothing)
                acc1_closed = (logits_closed.topk(1, dim=1)[1] == labels.view(-1, 1)).sum(dim=-1).float().mean().item() * 100
                acc5_closed = (logits_closed.topk(5, dim=1)[1] == labels.view(-1, 1)).sum(dim=-1).float().mean().item() * 100

                # Cross-modal alignment loss (L_align = L_NCE + 0.5 * L_sim)
                ground_truth = torch.tensor(gen_label(labels), dtype=data.dtype, device=device)
                loss_nce = 0.5 * (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth))

                text_features, _ = model.encode_text(text_inputs_all)
                text_features = F.normalize(text_features, dim=-1)
                z_norm = F.normalize(z_contrast, dim=-1)
                similarity = 100.0 * z_norm @ text_features.T
                loss_sim = F.cross_entropy(similarity, labels)
                loss_align = loss_nce + 0.5 * loss_sim

                acc1_open = (similarity.softmax(dim=-1).topk(1, dim=-1)[1] == labels.view(-1, 1)).sum(dim=-1).float().mean().item() * 100
                acc5_open = (similarity.softmax(dim=-1).topk(5, dim=-1)[1] == labels.view(-1, 1)).sum(dim=-1).float().mean().item() * 100

                # Cosine feature distillation anchor (L_Distill)
                if frozen_clip is not None:
                    with torch.no_grad():
                        z_frozen = F.normalize(frozen_clip.encode_image(data)[0], dim=-1)
                    loss_distill = (1.0 - (z_norm * z_frozen).sum(dim=-1)).mean()
                else:
                    loss_distill = torch.zeros((), device=device)

                # Masked language modeling loss (L_MLM) on raw class names
                if args.lambda_mlm > 0:
                    mlm_tokens, mlm_targets = [], []
                    for lbl in labels.tolist():
                        masked_tokens, masked_target = get_masked_sample(
                            target_classes[lbl], mlm_label_dict, masked_rate=0.2
                        )
                        mlm_tokens.append(masked_tokens)
                        mlm_targets.append(masked_target)
                    mlm_tokens = torch.tensor(mlm_tokens, dtype=torch.long, device=device)
                    mlm_targets = torch.tensor(mlm_targets, dtype=torch.long, device=device)
                    _, text_mlm_feats = model.encode_text(mlm_tokens)
                    loss_mlm = model.compute_mlm(text_mlm_feats, mlm_targets, u_mlm)['mlm_loss']
                else:
                    loss_mlm = torch.zeros((), device=device)

                # Composite objective (Eq. 10)
                total_loss = (
                    loss_ce
                    + loss_align
                    + args.lambda_mlm * loss_mlm
                    + args.lambda_distill * loss_distill
                ) / args.accumulation_steps

            loss_scaler.scale(total_loss).backward()

            if (step + 1) % args.accumulation_steps == 0 or (step + 1) == len(dataloader_train):
                loss_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                loss_scaler.step(optimizer)
                loss_scaler.update()
                lr_sched.step()

                with torch.no_grad():
                    ema_decay_eff = 1.0 - (1.0 - ema_decay) * args.accumulation_steps
                    for ep, p in zip(ema_model.parameters(), model.parameters()):
                        if p.requires_grad:
                            ep.data.mul_(ema_decay_eff).add_(p.data, alpha=1.0 - ema_decay_eff)
                optimizer.zero_grad()

            metric_logger.update(
                loss=total_loss.item() * args.accumulation_steps,
                loss_ce=loss_ce.item(),
                loss_nce=loss_nce.item(),
                loss_sim=loss_sim.item(),
                loss_distill=loss_distill.item(),
                loss_mlm=loss_mlm.item(),
                lr=optimizer.param_groups[0]['lr'],
                acc1=acc1_open,
                acc5=acc5_open,
                acc1_closed=acc1_closed,
                acc5_closed=acc5_closed,
            )

        print('Averaged stats:', metric_logger)
        log_stats = {'train_' + k: m.global_avg for k, m in metric_logger.meters.items()}
        save_model(args, epoch, model, optimizer, lr_sched, loss_scaler)

        eval_freq = args.eval_freq
        if epoch >= 20:
            eval_freq = 2
        if 'k400' in args.dataset and epoch >= 9:
            eval_freq = 1

        if (epoch + 1) % eval_freq == 0 or (epoch + 1) == args.epochs:
            evaluate(ema_model, dataloader_val, text_dict, num_aug, args.use_tcq, device, log_stats)

            if args.save_dir is not None:
                current_acc = log_stats.get('val_acc1_closed', log_stats.get('val_acc1', 0.0))
                if current_acc > max_accuracy:
                    max_accuracy = current_acc
                    print(f'New best accuracy: {max_accuracy:.3f}% -> saving checkpoint_best.pth')
                    torch.save(
                        {
                            'model': model.state_dict(),
                            'ema': ema_model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'lr_sched': lr_sched.state_dict(),
                            'scaler': loss_scaler.state_dict(),
                            'epoch': epoch,
                            'max_accuracy': max_accuracy,
                            'args': args,
                        },
                        os.path.join(args.save_dir, 'checkpoint_best.pth'),
                    )

        if args.save_dir is not None:
            log_stats['epoch'] = epoch
            with open(os.path.join(args.save_dir, 'log.txt'), 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_stats) + '\n')


if __name__ == '__main__':
    main()
