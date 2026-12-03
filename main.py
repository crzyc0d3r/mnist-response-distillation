"""Train and measure MNIST response distillation on CPU."""
import argparse
import html
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import load_mnist
from models import TeacherNet, StudentNet, distill_epoch


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        correct += (model(images).argmax(1) == labels).sum().item()
        total += len(images)
    return correct / total


@torch.inference_mode()
def latency(model, inputs, repeats=100):
    model.eval()
    for _ in range(10):
        model(inputs)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(inputs)
        timings.append((time.perf_counter() - start) * 1000)
    return statistics.median(timings)


def write_report(results, output):
    rows = "".join(
        f"<tr><th>{name}</th><td>{row['parameters']:,}</td><td>{row['accuracy']:.2%}</td>"
        f"<td>{row['median_batch_ms']:.3f} ms</td></tr>" for name, row in results['models'].items())
    bars = "".join(f'<p>{name}: {row["accuracy"]:.2%}</p><div style="background:#2d6a86;height:22px;width:{row["accuracy"] * 100:.2f}%"></div>'
                   for name, row in results['models'].items())
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>MNIST response distillation</title><style>body{{font:18px system-ui;max-width:900px;margin:50px auto;padding:20px;color:#193442;background:#f4f8fa}}td,th{{padding:14px;text-align:left}}table{{background:white;width:100%;border-collapse:collapse}}tr{{border-bottom:1px solid #ddd}}code{{font-size:14px}}</style>
<h1>MNIST response distillation</h1><p>Convolutional teacher → dense student, trained only on the teacher's probability distribution.</p>
<p>{results['train_examples']:,} training / {results['test_examples']:,} held-out test examples; {results['epochs']} epochs per model, seed {results['seed']}, CPU {results['threads']} threads.</p>
<table><tr><th>Model</th><th>Parameters</th><th>Test accuracy</th><th>Latency / batch of {results['latency_batch']}</th></tr>{rows}</table>
<h2>Held-out accuracy</h2>{bars}<p>The dense student has more parameters than this pooled CNN teacher. Simpler architecture does not imply a smaller parameter count. Timings depend on hardware and batch size; no fixed speedup is promised.</p>
<p>Subset run unless <code>--full</code> was selected. The original published accuracy and latency results are not reproduced by these measurements.</p>
<details><summary>Run evidence</summary><pre>{html.escape(json.dumps(results, indent=2))}</pre></details></html>"""
    (output / "index.html").write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Use all 60,000 train / 10,000 test examples")
    parser.add_argument("--train-limit", type=int, default=6000)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train = load_mnist(args.data_dir, limit=None if args.full else args.train_limit, seed=args.seed)
    test = load_mnist(args.data_dir, train=False, limit=None if args.full else args.test_limit, seed=args.seed + 1)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=64, shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=256)
    teacher, student = TeacherNet(), StudentNet()
    optimizer = torch.optim.Adam(teacher.parameters(), lr=0.001)
    history = {"teacher": [], "student": []}
    for epoch in range(args.epochs):
        teacher.train()
        total = count = 0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(teacher(images), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
            count += len(images)
        history['teacher'].append(total / count)
        print(f"teacher epoch {epoch+1}: loss {total/count:.4f}", flush=True)
    teacher.requires_grad_(False)
    teacher.zero_grad(set_to_none=True)
    optimizer = torch.optim.Adam(student.parameters(), lr=0.001)
    for epoch in range(args.epochs):
        loss = distill_epoch(teacher, student, train_loader, optimizer)
        history['student'].append(loss)
        print(f"student epoch {epoch+1}: KL loss {loss:.4f}", flush=True)
    batch = next(iter(test_loader))[0][:64]
    results = {"dataset": "MNIST", "torch_version": torch.__version__, "seed": args.seed,
               "epochs": args.epochs, "threads": args.threads, "train_examples": len(train),
               "test_examples": len(test), "latency_batch": len(batch), "history": history, "models": {}}
    for name, model in [("teacher", teacher), ("student", student)]:
        results['models'][name] = {"parameters": sum(p.numel() for p in model.parameters()),
                                  "accuracy": evaluate(model, test_loader),
                                  "median_batch_ms": latency(model, batch)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results, args.output)
    print(json.dumps(results['models'], indent=2))
    print(f"Report: {args.output.resolve() / 'index.html'}")


if __name__ == "__main__":
    main()
