"""Convolutional teacher, dense student, and response-only KL loss."""
import torch
from torch import nn
from torch.nn import functional as F


class TeacherNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 32, 5)
        self.pool = nn.MaxPool2d(5, 5)
        self.fc1 = nn.Linear(32 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv(x)))
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


class StudentNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def response_loss(student_logits, teacher_logits):
    """KL(teacher || student), T=1, batch mean; teacher is always detached."""
    return F.kl_div(F.log_softmax(student_logits, dim=1),
                    F.softmax(teacher_logits.detach(), dim=1),
                    reduction="batchmean")


def distill_epoch(teacher, student, loader, optimizer):
    teacher.eval()
    student.train()
    total = count = 0
    for inputs, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            targets = teacher(inputs)
        loss = response_loss(student(inputs), targets)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(inputs)
        count += len(inputs)
    return total / count
