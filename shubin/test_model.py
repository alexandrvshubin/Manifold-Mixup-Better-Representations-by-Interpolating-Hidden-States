import unittest
import torch
from torch.nn import functional as F
from shubin.model import MLP, interpolate, mixed_loss
from shubin.experiment import data, spectral, calibration


class Tests(unittest.TestCase):
    def test_interpolation(self):
        x = torch.tensor([[1., 2.], [3., 4.]])
        p = torch.tensor([1, 0])
        torch.testing.assert_close(interpolate(x, p, 1), x)
        torch.testing.assert_close(interpolate(x, p, 0), x[p])
        torch.testing.assert_close(interpolate(x, p, .5), torch.tensor([[2., 3.], [2., 3.]]))

    def test_soft_targets(self):
        logits = torch.randn(4, 10)
        y = torch.tensor([1, 2, 3, 4]); p = torch.tensor([3, 2, 1, 0])
        targets = .3 * F.one_hot(y, 10).float() + .7 * F.one_hot(y[p], 10).float()
        torch.testing.assert_close(mixed_loss(logits, y, p, .3), F.cross_entropy(logits, targets))

    def test_gradient_and_eval(self):
        x = torch.randn(8, 64); p = torch.arange(7, -1, -1)
        for k in range(4):
            model = MLP()
            torch.testing.assert_close(model(x, k, p, 1), model(x))
            mixed_loss(model(x, k, p, .4), torch.arange(8), p, .4).backward()
            for parameter in model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_split(self):
        x, y, xt, yt = data(11, 1)
        xs, ys, xts, yts = data(11, .25)
        self.assertEqual((len(x), len(xs), len(xt)), (1347, 336, 450))
        torch.testing.assert_close(xt, xts); torch.testing.assert_close(yt, yts)
        self.assertEqual(len(torch.unique(ys)), 10)

    def test_calibration(self):
        acc, ece, confidence = calibration(torch.tensor([[.8, .2], [.1, .9]]), torch.tensor([0, 1]))
        self.assertAlmostEqual(acc, 1)
        self.assertAlmostEqual(ece, .15, places=6)
        self.assertAlmostEqual(confidence, .85, places=6)

    def test_spectral(self):
        y = torch.arange(10).repeat_interleave(3)
        h = torch.tensor([[0., 0.], [1., 1.], [2., 2.]]).repeat(10, 1)
        tail, rank = spectral(h, y)
        self.assertAlmostEqual(tail, 0); self.assertAlmostEqual(rank, 1)


if __name__ == '__main__':
    unittest.main()
