import unittest
from unittest.mock import patch
import struct

import torch
from torch.utils.data import DataLoader, TensorDataset
from models import TeacherNet, StudentNet, response_loss, distill_epoch
from data import load_mnist


class DistillationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_native_shapes_and_parameter_counts(self):
        x = torch.rand(3, 1, 28, 28)
        for cls, count in [(TeacherNet, 67786), (StudentNet, 101770)]:
            model = cls()
            self.assertEqual(model(x).shape, (3, 10))
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)

    def test_loss_matches_explicit_kl(self):
        s = torch.randn(4, 10, dtype=torch.float64, requires_grad=True)
        t = torch.randn(4, 10, dtype=torch.float64, requires_grad=True)
        p = t.detach().softmax(1)
        explicit = (p * (p.log() - s.log_softmax(1))).sum(1).mean()
        torch.testing.assert_close(response_loss(s, t), explicit)
        response_loss(s, t).backward()
        self.assertIsNone(t.grad)
        torch.testing.assert_close(s.grad, (s.detach().softmax(1) - p) / 4)

    def test_distillation_updates_only_student(self):
        t, s = TeacherNet(), StudentNet()
        before_t = {k: v.clone() for k, v in t.state_dict().items()}
        before_s = {k: v.clone() for k, v in s.state_dict().items()}
        loader = DataLoader(TensorDataset(torch.randn(8, 1, 28, 28), torch.arange(8)), batch_size=4)
        value = distill_epoch(t, s, loader, torch.optim.Adam(s.parameters()))
        self.assertTrue(torch.isfinite(torch.tensor(value)))
        for k, v in t.state_dict().items():
            torch.testing.assert_close(v, before_t[k], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in t.parameters()))
        self.assertTrue(any(not torch.equal(v, before_s[k]) for k, v in s.state_dict().items()))

    def test_idx_reader_and_deterministic_subset(self):
        n = 4
        images = struct.pack('>IIII', 2051, n, 28, 28) + bytes(range(256)) * 12 + bytes(64)
        labels = struct.pack('>II', 2049, n) + bytes([0, 1, 2, 3])
        def fake_fetch(name, root):
            return images if 'images' in name else labels
        with patch('data.fetch', side_effect=fake_fetch):
            a = load_mnist('.', limit=3, seed=8)
            b = load_mnist('.', limit=3, seed=8)
        self.assertEqual(a.tensors[0].shape, (3, 1, 28, 28))
        torch.testing.assert_close(a.tensors[0], b.tensors[0])
        torch.testing.assert_close(a.tensors[1], b.tensors[1])

    def test_idx_reader_rejects_mismatch(self):
        with patch('data.fetch', return_value=b'\0' * 16):
            with self.assertRaises(ValueError):
                load_mnist('.')


if __name__ == '__main__':
    unittest.main()
