import math
import os
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
import tiktoken

from gpt import GPT, GPTConfig
from dataloader.parquet_dataloader import (
    load_parquet_texts,
    tokenize_and_pack,
    create_epoch_dataloaders,
)


def calc_loss_batch(batch, model, device, use_amp=False, amp_dtype=torch.bfloat16):
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)

    with torch.autocast(
        device_type="cuda",
        dtype=amp_dtype,
        enabled=(use_amp and device.type == "cuda"),
    ):
        logits = model(input_ids)
        loss = F.cross_entropy(
            logits.flatten(0, 1),
            labels.flatten(),
        )

    return loss


def calc_loss_loader(
    data_loader, model, device, num_batches=10, use_amp=False, amp_dtype=torch.bfloat16
):
    model_was_training = model.training
    model.eval()

    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            if num_batches is not None and i >= num_batches:
                break
            loss = calc_loss_batch(
                batch, model, device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            total_loss += loss.item()
            count += 1

    if model_was_training:
        model.train()

    if count == 0:
        return float("nan")
    return total_loss / count


def evaluate_model(
    model,
    train_loader,
    val_loader,
    device,
    eval_iter,
    use_amp=False,
    amp_dtype=torch.bfloat16,
):
    train_loss = calc_loss_loader(
        train_loader,
        model,
        device,
        num_batches=eval_iter,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    val_loss = calc_loss_loader(
        val_loader,
        model,
        device,
        num_batches=eval_iter,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    return train_loss, val_loss


@torch.no_grad()
def generate_text_simple(
    model, tokenizer, device, start_context, max_new_tokens=50, context_length=256
):
    model_was_training = model.training
    model.eval()

    ids = tokenizer.encode(start_context)
    idx = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_length:]
        logits = model(idx_cond)
        next_token_logits = logits[:, -1, :]
        next_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, next_id), dim=1)

    out = tokenizer.decode(idx[0].tolist())

    if model_was_training:
        model.train()

    return out


def generate_and_print_sample(model, tokenizer, device, start_context, context_length):
    sample = generate_text_simple(
        model=model,
        tokenizer=tokenizer,
        device=device,
        start_context=start_context,
        max_new_tokens=50,
        context_length=context_length,
    )
    print("\n=== Sample ===")
    print(sample)
    print("==============\n")


def plot_losses(
    epochs_seen, tokens_seen, train_losses, val_losses, out_path="loss.pdf"
):
    fig, ax1 = plt.subplots()

    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0.0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def save_checkpoint(model, optimizer, epoch, global_step, tokens_seen, out_path):
    ckpt = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "tokens_seen": tokens_seen,
    }
    torch.save(ckpt, out_path)


def load_checkpoint(model, optimizer, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    epoch = ckpt.get("epoch", 0)
    global_step = ckpt.get("global_step", -1)
    tokens_seen = ckpt.get("tokens_seen", 0)
    return epoch, global_step, tokens_seen


def get_lr(step, warmup_steps, max_steps, peak_lr, min_lr=1e-5):
    """Cosine decay with linear warmup."""
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (peak_lr - min_lr)


def train_model_simple(
    model,
    all_chunks,
    optimizer,
    device,
    num_epochs,
    batch_size,
    eval_freq,
    eval_iter,
    start_context,
    tokenizer,
    context_length,
    use_amp=False,
    amp_dtype=torch.bfloat16,
    grad_clip=1.0,
    checkpoint_dir=None,
    checkpoint_every=0,
    train_ratio=0.8,
    base_seed=123,
    num_workers=0,
    gradient_accumulation_steps=1,
    use_lr_schedule=False,
    warmup_steps=100,
    peak_lr=None,
    min_lr=1e-5,
):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = -1

    # Estimate total steps for LR schedule
    total_steps_estimate = 0
    if use_lr_schedule:
        # Rough estimate: chunks * epochs / (batch_size * grad_accum)
        total_steps_estimate = (
            len(all_chunks) * num_epochs // (batch_size * gradient_accumulation_steps)
        )

    # Create dataloaders once (re-shuffle each epoch inside the loop)
    train_loader, val_loader = create_epoch_dataloaders(
        all_chunks=all_chunks,
        batch_size=batch_size,
        train_ratio=train_ratio,
        seed=base_seed,
        num_workers=num_workers,
    )

    for epoch in range(num_epochs):
        model.train()

        # Re-shuffle by recreating dataloaders with a fresh seed
        if epoch > 0:
            train_loader, val_loader = create_epoch_dataloaders(
                all_chunks=all_chunks,
                batch_size=batch_size,
                train_ratio=train_ratio,
                seed=base_seed + epoch,
                num_workers=num_workers,
            )

        for micro_step, batch in enumerate(train_loader):
            loss = calc_loss_batch(
                batch=batch,
                model=model,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            loss = loss / gradient_accumulation_steps
            loss.backward()

            tokens_seen += batch["input_ids"].numel()
            global_step += 1

            if (micro_step + 1) % gradient_accumulation_steps == 0:
                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                if use_lr_schedule and peak_lr is not None:
                    lr = get_lr(
                        global_step, warmup_steps, total_steps_estimate, peak_lr, min_lr
                    )
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = lr

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    eval_iter=eval_iter,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                print(
                    f"Ep {epoch + 1} | Step {global_step:06d} | "
                    f"Train loss {train_loss:.4f} | Val loss {val_loss:.4f} | "
                    f"Tokens seen {tokens_seen:,}"
                )

            if (
                checkpoint_dir
                and checkpoint_every > 0
                and global_step > 0
                and global_step % checkpoint_every == 0
            ):
                os.makedirs(checkpoint_dir, exist_ok=True)
                ckpt_path = os.path.join(
                    checkpoint_dir, f"checkpoint_step_{global_step:06d}.pt"
                )
                save_checkpoint(
                    model, optimizer, epoch, global_step, tokens_seen, ckpt_path
                )
                print(f"Saved checkpoint -> {ckpt_path}")

        generate_and_print_sample(
            model=model,
            tokenizer=tokenizer,
            device=device,
            start_context=start_context,
            context_length=context_length,
        )

        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
            ckpt_path = os.path.join(
                checkpoint_dir, f"checkpoint_epoch_{epoch + 1:02d}.pt"
            )
            save_checkpoint(
                model, optimizer, epoch, global_step, tokens_seen, ckpt_path
            )
            print(f"Saved checkpoint -> {ckpt_path}")

    return train_losses, val_losses, track_tokens_seen, tokens_seen, global_step


def main(gpt_config, settings):
    torch.manual_seed(settings.get("seed", 123))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch version: {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"device: {device}")

    if device.type == "cuda":
        print(f"gpu name: {torch.cuda.get_device_name(0)}")

    use_amp = settings.get("use_amp", True) and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if settings.get("amp_dtype", "bf16").lower() == "bf16"
        else torch.float16
    )

    model = GPT(gpt_config).to(device)

    if settings.get("compile", False):
        model = torch.compile(model)
        print("Model compiled with torch.compile()")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        betas=settings.get("betas", (0.9, 0.95)),
        fused=(device.type == "cuda"),
    )

    tokenizer = tiktoken.get_encoding("gpt2")

    texts = load_parquet_texts(settings["data_dir"])
    all_chunks = tokenize_and_pack(texts, seq_len=gpt_config.max_seq_len)

    train_losses, val_losses, track_tokens_seen, tokens_seen, global_step = (
        train_model_simple(
            model=model,
            all_chunks=all_chunks,
            optimizer=optimizer,
            device=device,
            num_epochs=settings["num_epochs"],
            batch_size=settings["batch_size"],
            eval_freq=settings["eval_freq"],
            eval_iter=settings["eval_iter"],
            start_context=settings.get("start_context", "Every effort moves you"),
            tokenizer=tokenizer,
            context_length=gpt_config.max_seq_len,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            grad_clip=settings.get("grad_clip", 1.0),
            checkpoint_dir=settings.get("checkpoint_dir"),
            checkpoint_every=settings.get("checkpoint_every", 0),
            train_ratio=settings.get("train_ratio", 0.8),
            base_seed=settings.get("seed", 123),
            num_workers=settings.get("num_workers", 0),
            gradient_accumulation_steps=settings.get("gradient_accumulation_steps", 1),
            use_lr_schedule=settings.get("use_lr_schedule", False),
            warmup_steps=settings.get("warmup_steps", 100),
            peak_lr=settings.get("peak_lr"),
            min_lr=settings.get("min_lr", 1e-5),
        )
    )

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "track_tokens_seen": track_tokens_seen,
        "tokens_seen": tokens_seen,
        "global_step": global_step,
        "model": model,
        "optimizer": optimizer,
        "device": device,
    }


if __name__ == "__main__":
    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 256,
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.1,
        "qkv_bias": False,
    }

    gpt_cfg = GPTConfig(
        vocab_size=50257,
        max_seq_len=1024,
        embedding_dim=768,
        num_layers=6,
        num_heads=8,
        drop_rate=0.1,
        qkv_bias=False,
        activation="gelu",
    )

    OTHER_SETTINGS = {
        "seed": 123,
        "learning_rate": 5e-4,
        "num_epochs": 10,
        "batch_size": 32,
        "weight_decay": 0.1,
        "betas": (0.9, 0.95),
        "num_workers": max(1, (os.cpu_count() or 8) // 2),
        "eval_freq": 100,
        "eval_iter": 10,
        "grad_clip": 1.0,
        "use_amp": True,
        "amp_dtype": "bf16",
        "data_dir": "./data/parquet_out_test/",
        "train_ratio": 0.8,
        "start_context": "Every effort moves you",
        "checkpoint_dir": "checkpoints",
        "checkpoint_every": 1000,
        "final_model_path": "model.pth",
        "loss_plot_path": "loss.pdf",
        "compile": True,
        "gradient_accumulation_steps": 4,
        "use_lr_schedule": True,
        "warmup_steps": 100,
        "peak_lr": 5e-4,
        "min_lr": 1e-5,
    }

    results = main(gpt_cfg, OTHER_SETTINGS)

    train_losses = results["train_losses"]
    val_losses = results["val_losses"]
    tokens_seen_curve = results["track_tokens_seen"]
    model = results["model"]

    if len(train_losses) > 0:
        epochs_seen = torch.linspace(
            0,
            OTHER_SETTINGS["num_epochs"],
            len(train_losses),
        )
        plot_losses(
            epochs_seen=epochs_seen,
            tokens_seen=tokens_seen_curve,
            train_losses=train_losses,
            val_losses=val_losses,
            out_path=OTHER_SETTINGS["loss_plot_path"],
        )

    torch.save(model.state_dict(), OTHER_SETTINGS["final_model_path"])
    print(f"Saved model -> {OTHER_SETTINGS['final_model_path']}")

    reloaded_model = GPT(gpt_cfg)
    reloaded_model.load_state_dict(
        torch.load(OTHER_SETTINGS["final_model_path"], map_location="cpu")
    )
    print("Reloaded model weights successfully.")
