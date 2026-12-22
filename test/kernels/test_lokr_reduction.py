"""Long BF16 reductions in the torch LoKr linear bypass."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import torch
import torch.nn.functional as F

from lycoris.functional import lokr


class GroupMix(unittest.TestCase):
    def test_cpu_keeps_linear(self):
        x = torch.randn(2048, 128, 4, dtype=torch.bfloat16)
        w = torch.randn(4, 4, dtype=x.dtype, requires_grad=True)
        with patch.object(lokr.KronMixFn, "apply", side_effect=AssertionError):
            torch.testing.assert_close(lokr._mix_groups(x, w), F.linear(x, w))

    def test_functional_gradient(self):
        x = torch.randn(3, 4, 128)
        w = torch.randn(2, 4)
        dw = torch.func.grad(lambda w: lokr.KronMixFn.apply(x.mT, w).sum())(w)
        torch.testing.assert_close(dw, x.sum((0, 2)).expand_as(w))

    def test_higher_order(self):
        x = torch.randn(2, 4, 32, requires_grad=True)
        w = torch.randn(2, 4, requires_grad=True)
        dy = torch.randn(2, 32, 2)

        def mixed_grad(fn):
            dw = torch.autograd.grad(fn(x.mT, w), w, dy, create_graph=True)[0]
            return torch.autograd.grad(dw.sum(), x)[0]

        torch.testing.assert_close(
            mixed_grad(lokr.KronMixFn.apply), mixed_grad(F.linear)
        )


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda is not None
    and torch.cuda.is_bf16_supported()
    and lokr._HAS_BMM_OUT_DTYPE,
    "requires CUDA BF16 and bmm with FP32 output",
)
class CudaGroupMix(unittest.TestCase):
    def test_dispatch(self):
        x = torch.empty(2048, 128, 4, dtype=torch.bfloat16, device="cuda")
        w = x.new_empty(4, 4, requires_grad=True)
        with patch.object(lokr.KronMixFn, "apply") as mix:
            lokr._mix_groups(x[:-1], w)
            lokr._mix_groups(x, w.detach())
            lokr._mix_groups(x.float(), w.float())
            lokr._mix_groups(x, w.repeat(2, 1))
            with torch.no_grad():
                lokr._mix_groups(x, w)
            mix.assert_not_called()
            lokr._mix_groups(x, w)
            mix.assert_called_once_with(x, w)

    @unittest.skipUnless(find_spec("triton"), "requires CUDA Inductor")
    def test_dynamic_compile_keeps_forward_and_input_gradient(self):
        # Bounding the two factor dimensions separately can turn the original
        # mm into a pointwise reduction with different BF16 rounding.
        torch.manual_seed(23)
        x = torch.randn(
            2049, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        w = torch.randn(4, 4, device="cuda", requires_grad=True)
        dy = torch.randn_like(x)

        def run(fn):
            with torch.autocast("cuda", torch.bfloat16):
                y = torch.compile(fn, fullgraph=True, dynamic=True)(x.mT, w)
            return y, torch.autograd.grad(y, x, dy.mT)[0]

        ref = run(lambda x, w: F.linear(x, w))
        torch.testing.assert_close(run(lokr._mix_groups), ref, rtol=0, atol=0)

    def test_bypass_gradient(self):
        # A non-square W1 and odd token count expose transposes and dropped tails.
        torch.manual_seed(17)
        x = torch.randn(2, 1025, 64, device="cuda", requires_grad=True)
        w1 = torch.randn(2, 4, device="cuda", requires_grad=True)
        w2 = torch.randn(128, 16, device="cuda", requires_grad=True)
        dy = torch.randn(2, 1025, 256, device="cuda", dtype=torch.bfloat16)

        def bypass(x, w1, w2):
            return lokr.kron_bypass(x, w1, None, None, w2, None, None, backend="torch")

        with torch.autocast("cuda", torch.bfloat16):
            h = F.linear(x.unflatten(-1, (4, 16)), w2)
            ref = F.linear(h.mT, w1).mT.flatten(-2)
        dx, dw2 = torch.autograd.grad(ref, (x, w2), dy)
        dw1 = (dy.unflatten(-1, (2, 128)).double() @ h.detach().mT.double()).sum((0, 1))

        for fn in (bypass, torch.compile(bypass, fullgraph=True, backend="aot_eager")):
            with torch.autocast("cuda", torch.bfloat16):
                out = fn(x, w1, w2)
            grads = torch.autograd.grad(out, (x, w1, w2), dy)
            torch.testing.assert_close(out, ref)
            torch.testing.assert_close(grads[0], dx)
            torch.testing.assert_close(grads[2], dw2)
            self.assertEqual(grads[1].dtype, w1.dtype)
            error = (grads[1] - dw1).norm() / dw1.norm()
            self.assertLess(error.item(), 0.004)
