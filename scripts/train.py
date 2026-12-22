"""Обучение одной или всех стратегий ruRoBERTa-large."""

import argparse
import gc
import math
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import get_linear_schedule_with_warmup

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_dataset import LABELS
from scripts.model_info import STRATEGIES, WEIGHTS_REVISION, ensure_weights
from scripts.preprocess import MAX_LENGTH, MODEL, TOKENIZER_DIR, load_tokenizer
from src.experiment import METRICS, MODELS, Reviews, predict, save_json, scores
from src.model import configure_training, load_classifier


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_epoch(model, data, optimizer, scheduler, args, epoch, bf16):
    model.train()
    device = data.inputs.device
    losses, labels, guesses = [], [], []
    steps = math.ceil(len(data.ids) / args.batch_size)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    for step, (_, batch) in enumerate(data.batches(args.batch_size, args.seed + epoch), start=1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            result = model(**batch)
        n = len(batch["labels"])
        (result.loss * n).backward()
        if (step - 1) % args.accumulate == 0:
            group_size = 0
        group_size += n
        losses.append(result.loss.detach() * n)
        labels.append(batch["labels"])
        guesses.append(result.logits.detach().argmax(-1))
        if step % args.accumulate == 0 or step == steps:
            torch._foreach_div_([p.grad for p in params], group_size)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if step % 200 == 0 or step == steps:
            print(f"  {step}/{steps}  loss={torch.stack(losses).sum().item()/sum(map(len, labels)):.4f}",
                  flush=True)
    return {"loss": torch.stack(losses).sum().item() / len(data.ids),
            **scores(torch.cat(labels).tolist(), torch.cat(guesses).tolist())}


def train(name, train_set, validation, tokenizer, args):
    device = train_set.inputs.device
    cuda = device.type == "cuda"
    bf16 = cuda and torch.cuda.is_bf16_supported()
    model = load_classifier(TOKENIZER_DIR, tokenizer, LABELS, seed=args.seed).to(device)
    configure_training(model, STRATEGIES[name])
    groups = [{"params": list(model.classifier.parameters()), "lr": args.head_lr}]
    encoder = [p for p in model.roberta.parameters() if p.requires_grad]
    if encoder:
        groups.append({"params": encoder, "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=cuda)
    updates = math.ceil(len(train_set.ids) / (args.batch_size * args.accumulate))
    # Прогрев ограничен половиной эпохи, даже при большом лимите эпох.
    scheduler = get_linear_schedule_with_warmup(optimizer, updates // 2, args.epochs * updates)
    folder = MODELS / name
    folder.mkdir(exist_ok=True, parents=True)
    model.config.architectures = [model.__class__.__name__]
    model.config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    info = dict(strategy=name, model=MODEL, revision=WEIGHTS_REVISION,
                seed=args.seed, batch_size=args.batch_size, accumulate=args.accumulate,
                max_length=MAX_LENGTH, max_epochs=args.epochs, patience=args.patience,
                encoder_lr=args.encoder_lr if encoder else 0, head_lr=args.head_lr,
                optimizer="AdamW", weight_decay=0.01, warmup_steps=updates // 2,
                updates_per_epoch=updates, precision="bf16" if bf16 else "fp32",
                device=torch.cuda.get_device_name(device) if cuda else "CPU",
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                total=sum(p.numel() for p in model.parameters()), history=[], best_epoch=0,
                finished=False)
    history_path = METRICS / f"history_{name}.json"
    save_json(history_path, info)
    best = -1
    for epoch in range(1, args.epochs + 1):
        print(f"{name} · эпоха {epoch}/{args.epochs}", flush=True)
        sync(device)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        training = train_epoch(model, train_set, optimizer, scheduler, args, epoch, bf16)
        sync(device)
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
        valid, _ = predict(model, validation, args.batch_size, bf16)
        sync(device)
        valid_time = time.perf_counter() - start - elapsed
        info["history"].append(dict(epoch=epoch, train=training, validation=valid,
                                     train_seconds=elapsed, validation_seconds=valid_time,
                                     peak_mib=peak, head_lr_end=optimizer.param_groups[0]["lr"]))
        if valid["f1_macro"] > best:
            best = valid["f1_macro"]
            info["best_epoch"] = epoch
            tmp = folder / "best.tmp"
            save_file(model.state_dict(), str(tmp), metadata={"format": "pt"})
            tmp.replace(folder / "model.safetensors")
        print(f"Валидация F1-macro={valid['f1_macro']:.4f}, лучшая эпоха {info['best_epoch']}, "
              f"обучение {elapsed:.1f} с, пик {peak} МиБ", flush=True)
        save_json(history_path, info)
        if args.patience and epoch - info["best_epoch"] >= args.patience:
            print("Ранняя остановка", flush=True)
            break
    info["finished"] = True
    save_json(history_path, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["all", *STRATEGIES], default="all")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--patience", type=int, default=2, help="0 отключает раннюю остановку")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Заново обучить уже сохранённые модели")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulate) < 1 or args.patience < 0:
        parser.error("Проверь количество эпох, размер батча, накопление и patience")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    ensure_weights()
    train_set, validation = Reviews("train", device), Reviews("validation", device)
    for name in STRATEGIES if args.strategy == "all" else [args.strategy]:
        if (MODELS / name / "model.safetensors").exists() and not args.overwrite:
            print(f"{name} уже существует. Для повторного обучения укажи --overwrite")
            continue
        train(name, train_set, validation, tokenizer, args)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
