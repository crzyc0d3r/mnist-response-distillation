# MNIST response distillation

Train a convolutional teacher on MNIST, then train a dense student to match its probability distribution. This is a runnable CPU implementation of response-based knowledge distillation: the student uses pure KL divergence at temperature 1, without hard-label loss. It demonstrates how an architecture can avoid convolution while learning from a teacher.

The teacher is `Conv2d(1,32,5) → ReLU → MaxPool2d(5) → Linear(512,128) → ReLU → Linear(128,10)`. The student is `Linear(784,128) → ReLU → Linear(128,10)`. These exact dimensions make the student **101,770 parameters**, versus **67,786** for the teacher. A simpler architecture can contain more parameters; this project does not promise model-size reduction or a fixed speedup.

## Code map

| File | Responsibility |
|---|---|
| `models.py` | Native PyTorch teacher/student, detached teacher KL loss, and student training epoch. |
| `data.py` | Downloads the four original MNIST files, verifies their checksums and IDX structure, selects repeatable subsets, and normalizes pixels. |
| `main.py` | Trains the teacher using labels, freezes it, distills the student, evaluates held-out accuracy, measures CPU latency, and writes JSON/HTML results. |
| `test_models.py` | Verifies model dimensions, parameter counts, exact KL gradients, unchanged teacher weights, and dataset parsing. |
| `requirements.txt` | PyTorch dependency; torchvision is unnecessary. |

```mermaid
flowchart LR
    D[MNIST training images and labels] --> T[CNN teacher: cross entropy]
    D --> S[Dense student]
    T --> F[Frozen teacher probabilities]
    F --> K[KL teacher to student: T=1]
    S --> K
    K --> U[Update only student weights]
    U --> S
    E[Separate MNIST test images] --> V[Accuracy and latency measurements]
    T --> V
    S --> V
    V --> R[metrics.json and HTML report]
```

## Run

Requires Python 3.10+ and PyTorch; CPU is used explicitly. No API key or paid service is required. The first run downloads approximately 12 MB of public MNIST data and caches it in `data/`.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python main.py
python -m http.server 8906 --bind 127.0.0.1 --directory artifacts
```

Open [the local results](http://127.0.0.1:8906/). The default run uses a seeded subset of 6,000 training and 1,000 test examples, with five epochs for each model. Labels train the teacher and evaluate test accuracy; student training ignores labels. To run the full native dataset:

```powershell
python main.py --full --epochs 5 --output artifacts/full
```

Use `--train-limit`, `--test-limit`, `--seed`, `--threads`, `--data-dir`, and `--output` to change the experiment. Downloaded data and generated reports are excluded from Git.

## Measurement limits

Teacher and student both receive the same training images; held-out testing uses the separate MNIST test split. Subset training verifies the workflow, not published full-dataset accuracy. The implementation fills in forward-pass and dataset setup omitted from abbreviated diagrams. Latency is the median of 100 warmed CPU forward passes on a batch of up to 64; hardware, thread count, and batch size affect the result. No published accuracy or 35% speed claim is asserted. The default run does not train DistilBERT or reproduce larger language-model distillation.

## References

- [PyTorch knowledge distillation tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
- [PyTorch KL divergence semantics](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.kl_div.html)
- [Torchvision MNIST loader and file checksums](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)
- [Original MNIST dataset](https://yann.lecun.org/exdb/mnist/)
