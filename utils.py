# Adapted from MAE (https://github.com/facebookresearch/mae) and OpenAI CLIP

from collections import defaultdict, deque
import datetime
import os
import random
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def tokenize(texts: Union[str, List[str]], context_length: int = 77) -> torch.LongTensor:
    """Tokenize input text string(s) into fixed-length CLIP token sequences with safe truncation."""
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder['<|startoftext|>']
    eot_token = _tokenizer.encoder['<|endoftext|>']
    result = torch.zeros(len(texts), context_length, dtype=torch.long)

    for i, text in enumerate(texts):
        tokens = _tokenizer.encode(text)
        if len(tokens) > context_length - 2:
            tokens = tokens[: context_length - 2]
        tokens = [sot_token] + tokens + [eot_token]
        result[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)

    return result


def load_word_index_mapping(txt_file: Optional[str]) -> Dict[str, int]:
    """Load word-to-index vocabulary mapping for masked language modeling (MLM)."""
    word_to_index: Dict[str, int] = {}
    if not txt_file or not os.path.exists(txt_file):
        return word_to_index

    with open(txt_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                word_to_index[parts[0].lower()] = int(parts[1])
    return word_to_index


def replace_masked_tokens(
    words: List[str],
    candidate_positions: List[int],
    num_mlm_preds: int,
    word_mlm_ids: List[int],
    context_length: int = 77,
) -> Tuple[List[int], List[int]]:
    """Mask selected class-name words and produce aligned token IDs and MLM target labels."""
    pred_positions = set(candidate_positions[:num_mlm_preds])
    masked_words = ['mask' if idx in pred_positions else word for idx, word in enumerate(words)]

    sot_token = _tokenizer.encoder['<|startoftext|>']
    eot_token = _tokenizer.encoder['<|endoftext|>']

    words_tokens: List[int] = []
    mlm_labels: List[int] = [-100]
    for idx, word in enumerate(masked_words):
        sub_tokens = _tokenizer.encode(word)
        words_tokens.extend(sub_tokens)
        if idx in pred_positions:
            mlm_labels.extend([word_mlm_ids[idx]] + [-100] * (len(sub_tokens) - 1))
        else:
            mlm_labels.extend([-100] * len(sub_tokens))

    all_tokens = [sot_token] + words_tokens + [eot_token]
    mlm_labels.append(-100)

    if len(all_tokens) > context_length:
        all_tokens = all_tokens[:context_length]
        mlm_labels = mlm_labels[:context_length]

    token_ids = torch.zeros(context_length, dtype=torch.long)
    label_ids = torch.full((context_length,), -100, dtype=torch.long)
    token_ids[: len(all_tokens)] = torch.tensor(all_tokens, dtype=torch.long)
    label_ids[: len(mlm_labels)] = torch.tensor(mlm_labels, dtype=torch.long)

    return token_ids.tolist(), label_ids.tolist()


def get_masked_sample(
    text: str,
    mlm_label_dict: Dict[str, int],
    masked_rate: float = 0.2,
) -> Tuple[List[int], List[int]]:
    """Generate a randomly masked class-name sample and target labels for L_MLM."""
    words = text.lower().split()
    word_mlm_ids = [mlm_label_dict.get(word, 0) for word in words]
    candidate_positions = list(range(len(words)))
    random.shuffle(candidate_positions)
    num_mlm_preds = max(1, round(len(candidate_positions) * masked_rate))
    return replace_masked_tokens(words, candidate_positions, num_mlm_preds, word_mlm_ids)


def text_prompt(
    path_classes: str,
    path_mlm: Optional[str] = None,
) -> Tuple[torch.LongTensor, int, Dict[int, torch.LongTensor], Dict[int, str]]:
    """Load raw category labels or standard templates from CSV and tokenize them into prompt tensors."""
    del path_mlm  # Kept as optional argument for interface compatibility
    df = pd.read_csv(path_classes)
    classes_list = df['name'].tolist()

    if 'id' in df.columns:
        classes_dict = {int(row['id']): str(row['name']) for _, row in df.iterrows()}
    else:
        classes_dict = {i: str(name) for i, name in enumerate(classes_list)}

    prompt_cols = [col for col in df.columns if col.startswith('prompt')]
    if not prompt_cols:
        prompt_cols = ['name']

    text_dict: Dict[int, torch.LongTensor] = {}
    for idx, col_name in enumerate(prompt_cols):
        prompts = []
        for _, row in df.iterrows():
            val = row[col_name]
            if pd.isna(val) or not str(val).strip():
                prompts.append(f"A video of a person performing {row['name']}")
            else:
                prompts.append(str(val))
        text_dict[idx] = tokenize(prompts)

    base_prompts = [f'A video of {name}' for name in classes_list]
    classes = tokenize(base_prompts)

    return classes, len(prompt_cols), text_dict, classes_dict


def gen_label(labels: Union[torch.Tensor, np.ndarray, List[int]]) -> np.ndarray:
    """Build symmetric binary ground-truth matrix for in-batch contrastive KL loss."""
    if isinstance(labels, torch.Tensor):
        arr = labels.detach().cpu().numpy()
    else:
        arr = np.asarray(labels)
    return (arr[:, None] == arr[None, :]).astype(np.float64)


class KLLoss(nn.Module):
    """Symmetric KL divergence loss used for batch cross-modal contrastive alignment (L_NCE)."""

    def __init__(self):
        super().__init__()
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, prediction: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(prediction, dim=1)
        target_probs = F.softmax(label * 10.0, dim=1)
        return self.kl_div(log_probs, target_probs)


class SmoothedValue:
    """Track a series of scalar metrics and report rolling-window and global averages."""

    def __init__(self, window_size: int = 20, fmt: Optional[str] = None):
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt or '{median:.4f} ({global_avg:.4f})'

    def update(self, value: float, n: int = 1) -> None:
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self) -> None:
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        self.count = int(t[0].item())
        self.total = t[1].item()

    @property
    def median(self) -> float:
        return torch.tensor(list(self.deque)).median().item()

    @property
    def avg(self) -> float:
        return torch.tensor(list(self.deque), dtype=torch.float32).mean().item()

    @property
    def global_avg(self) -> float:
        return self.total / self.count if self.count > 0 else 0.0

    @property
    def max(self) -> float:
        return max(self.deque)

    @property
    def value(self) -> float:
        return self.deque[-1]

    def __str__(self) -> str:
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value,
        )


class MetricLogger:
    """Structured training and evaluation progress logger."""

    def __init__(self, delimiter: str = '\t'):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs) -> None:
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr: str):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attr}'")

    def __str__(self) -> str:
        return self.delimiter.join(f'{name}: {meter}' for name, meter in self.meters.items())

    def synchronize_between_processes(self) -> None:
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name: str, meter: SmoothedValue) -> None:
        self.meters[name] = meter

    def log_every(self, iterable, print_freq: int, header: str = ''):
        start_time = time.time()
        end = start_time
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        num_iters = len(iterable)
        space_fmt = f':{len(str(num_iters))}d'

        log_fields = [
            header,
            f'[{{0{space_fmt}}}/{{1}}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
            'data: {data}',
        ]
        if torch.cuda.is_available():
            log_fields.append('max mem: {memory:.0f}')
        log_msg = self.delimiter.join(log_fields)
        mb = 1024.0 * 1024.0

        for i, obj in enumerate(iterable):
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == num_iters - 1:
                eta_seconds = iter_time.global_avg * (num_iters - i)
                eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    print(
                        log_msg.format(
                            i,
                            num_iters,
                            eta=eta_str,
                            meters=str(self),
                            time=str(iter_time),
                            data=str(data_time),
                            memory=torch.cuda.max_memory_allocated() / mb,
                        )
                    )
                else:
                    print(
                        log_msg.format(
                            i,
                            num_iters,
                            eta=eta_str,
                            meters=str(self),
                            time=str(iter_time),
                            data=str(data_time),
                        )
                    )
            end = time.time()

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f'{header} Total time: {total_time_str} ({total_time / max(1, num_iters):.4f} s / it)')


def _find_latest_checkpoint(save_dir: Optional[str]) -> Optional[str]:
    if not save_dir or not os.path.isdir(save_dir):
        return None
    ckpts = [x for x in os.listdir(save_dir) if x.startswith('checkpoint-') and x.endswith('.pth')]
    epochs = sorted(int(x[len('checkpoint-'): -len('.pth')]) for x in ckpts)
    for epoch in reversed(epochs):
        ckpt_path = os.path.join(save_dir, f'checkpoint-{epoch}.pth')
        try:
            torch.load(ckpt_path, map_location='cpu')
            return ckpt_path
        except Exception as exc:
            print(f'Failed to load checkpoint {ckpt_path}: {exc}')
    return None


def load_model(args, model: nn.Module, optimizer, lr_sched, loss_scaler) -> int:
    """Resume training from a checkpoint or initialize trainable weights from a pretrained checkpoint."""
    if args.resume is None and args.auto_resume:
        args.resume = _find_latest_checkpoint(args.save_dir)
        if args.resume:
            print(f'Auto-resuming from checkpoint: {args.resume}')

    if args.resume:
        print(f'Resuming from: {args.resume}')
        ckpt = torch.load(args.resume, map_location='cpu')
        missing_keys, unexpected_keys = model.load_state_dict(ckpt['model'], strict=False)
        if missing_keys or unexpected_keys:
            print(f'Loaded checkpoint with {len(missing_keys)} missing and {len(unexpected_keys)} unexpected keys.')

        if optimizer is not None and 'optimizer' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer'])
            except Exception as exc:
                print(f'Skipping optimizer state due to mismatch: {exc}')
        if lr_sched is not None and 'lr_sched' in ckpt:
            try:
                lr_sched.load_state_dict(ckpt['lr_sched'])
            except Exception:
                pass
        scaler_state = ckpt.get('loss_scaler', ckpt.get('scaler'))
        if loss_scaler is not None and scaler_state is not None:
            try:
                loss_scaler.load_state_dict(scaler_state)
            except Exception:
                pass
        return int(ckpt.get('next_epoch', ckpt.get('epoch', -1) + 1))

    if args.pretrain:
        print(f'Loading pretrained trainable weights from: {args.pretrain}')
        ckpt = torch.load(args.pretrain, map_location='cpu')
        state_dict = ckpt.get('model', ckpt)
        for name, param in model.named_parameters():
            if not param.requires_grad and name in state_dict:
                del state_dict[name]
        load_info = model.load_state_dict(state_dict, strict=False)
        print(load_info)

    return 0


def save_model(args, epoch: int, model: nn.Module, optimizer, lr_sched, loss_scaler) -> None:
    """Save trainable parameter checkpoints and optionally prune older checkpoints."""
    if args.save_dir is None:
        return
    if (epoch + 1) % args.save_freq != 0 and (epoch + 1) != args.epochs:
        return

    os.makedirs(args.save_dir, exist_ok=True)
    params = dict(model.named_parameters())
    # Save trainable weights and non-parameter buffers (e.g., sinusoidal SAPE buffers)
    trainable_state = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if (name not in params) or params[name].requires_grad
    }

    torch.save(
        {
            'model': trainable_state,
            'optimizer': optimizer.state_dict(),
            'lr_sched': lr_sched.state_dict(),
            'loss_scaler': loss_scaler.state_dict(),
            'next_epoch': epoch + 1,
        },
        os.path.join(args.save_dir, f'checkpoint-{epoch}.pth'),
    )

    should_remove = args.auto_remove
    if 'k400' in args.dataset and epoch >= 9:
        should_remove = False
    if 'ssv2' in args.dataset and epoch >= 40:
        should_remove = False

    if should_remove:
        for fname in os.listdir(args.save_dir):
            if not (fname.startswith('checkpoint-') and fname.endswith('.pth')):
                continue
            try:
                ckpt_epoch = int(fname[len('checkpoint-'): -len('.pth')])
            except ValueError:
                continue
            if ckpt_epoch < epoch:
                os.remove(os.path.join(args.save_dir, fname))
