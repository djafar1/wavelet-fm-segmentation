"""Synthetic CPU contracts; genuine B8/CUDA/BF16 admission is separate."""
from copy import deepcopy
import hashlib
import io
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F
from torch import nn

from config import load_config, validate_config
from engine import optimizer_for
from models import build_segmenter
from models.mostafa_direct_hf_ag import ARCHITECTURES, DirectHFResidual, signed_haar_inputs


ROOT = Path(__file__).resolve().parents[1]


def study_config(aid):
    return load_config(ROOT / "configs" / f"mostafa_direct_hf_{aid}.yaml")


class SpatialFixture(nn.Module):
    """Explicit deterministic test fixture, not a pretrained DINO claim."""
    def __init__(self):
        super().__init__()
        self.out_channels, self.patch_size, self.calls, self.test_fixture = (768,) * 4, 16, 0, True
        self.base = nn.Parameter(torch.linspace(-.6, .8, 768 * 3).reshape(768, 3, 1, 1), requires_grad=False)
        self.adapter = nn.Parameter(torch.zeros_like(self.base))

    def forward(self, x):
        self.calls += 1
        grid = F.conv2d(F.avg_pool2d(x, 16, 16), self.base + self.adapter)
        return tuple(grid * (i + 1) + i / 19 for i in range(4))

    def metadata(self):
        return dict(test_fixture=True, checkpoint=None, normalization=dict(
            mean=[.485, .456, .406], std=[.229, .224, .225]))


def digest(module):
    h = hashlib.sha256()
    for name, x in module.state_dict().items():
        h.update(name.encode()); h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


class DirectHFAgTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_signed_haar_validity_energy_and_orientation(self):
        torch.manual_seed(16)
        x = torch.rand(2, 3, 448, 448)
        ll, bands, energy, support = signed_haar_inputs(x)
        torch.testing.assert_close(ll, F.avg_pool2d(x, 2), atol=1e-7, rtol=1e-6)
        self.assertTrue(all(b.dtype == torch.float32 and b.abs().max() <= 2 for b in bands))
        torch.testing.assert_close(energy, torch.sqrt(sum(b.square() for b in bands) + 1e-6))
        y = 2 * x - 1
        a,b,c,d = y[...,::2,::2],y[...,::2,1::2],y[...,1::2,::2],y[...,1::2,1::2]
        for observed, expected in zip(bands, [(a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2]):
            self.assertTrue(torch.equal(observed, expected))
        valid = torch.ones(2,448,448,dtype=torch.bool); valid[:,:,0] = False
        _, high, energy, support = signed_haar_inputs(x,valid)
        self.assertTrue(all((b.masked_select(~support.expand_as(b)) == 0).all() for b in high))
        self.assertTrue((energy.masked_select(~support.expand_as(energy)) == 0).all())
        for value in [0.,.5,1.]:
            _, high, e, _ = signed_haar_inputs(torch.full_like(x,value))
            self.assertTrue(all((b == 0).all() for b in high))
            self.assertTrue(torch.isfinite(e).all())

    def test_all_routes_unchanged_head_and_zero_lambda_parity(self):
        x = torch.rand(1,3,448,448)
        ref = build_segmenter(study_config("C_ll_only"), SpatialFixture()).eval()
        initial_head, initial_backbone = digest(ref.decoder), digest(ref.backbone)
        with torch.no_grad(): reference = ref(x)
        del ref
        outputs = {}
        overhead = dict(A=0,B=0,C=0,D=777*768*9+768+1,E=771*768*9+768+1,F=10*9+1+1,G=4*9+1+1)
        for aid in ARCHITECTURES:
            model = build_segmenter(study_config(aid), SpatialFixture()).eval()
            self.assertEqual(digest(model.decoder), initial_head)
            self.assertEqual(digest(model.backbone), initial_backbone)
            with torch.no_grad(): out = model(x)
            self.assertEqual(tuple(out.shape),(1,1,448,448));self.assertEqual(model.backbone.calls,1)
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(model.last_grids['head_inputs'],[[256,28,28]]*4)
            self.assertEqual(model.decoder.last_grids['branch_grids'],[(224,224),(112,112),(56,56),(28,28)])
            if aid[0] in 'DEFG': self.assertTrue(torch.equal(out,reference))
            count=sum(p.numel() for p in model.fusion.parameters()) if model.fusion else 0
            self.assertEqual(count,overhead[aid[0]])
            optimizer_for(model,study_config(aid))
            buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
            model.load_state_dict(torch.load(buffer,weights_only=True),strict=True)
            outputs[aid[0]]=out
            del model
        self.assertFalse(torch.equal(outputs['B'],outputs['C']))

    def test_external_residual_two_steps_and_shared_conv(self):
        for base_width,hf_width in [(768,9),(768,3),(1,9),(1,3)]:
            m=DirectHFResidual(base_width,hf_width)
            opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
            b=torch.rand(1,base_width,14,14); h=torch.rand(1,hf_width,14,14)
            self.assertTrue(torch.equal(m(b,h),b))
            for step in range(2):
                opt.zero_grad(set_to_none=True);m(b,h).square().mean().backward()
                self.assertTrue(torch.isfinite(m.lam.grad));self.assertNotEqual(float(m.lam.grad),0)
                self.assertEqual(float(m.conv.weight.grad.norm())==0,step==0)
                opt.step()

    def test_config_rejects_changes_and_historical_semantics(self):
        cfg=study_config('D_early_raw9')
        for path,value in [('hf_input_policy','mostafa_01_v1'),('synthesis_family','transpose'),('detail_encoder','cnn_b28')]:
            bad=deepcopy(cfg);bad[path]=value
            with self.assertRaises(ValueError):validate_config(bad)
        for key,value in [('epochs',199),('seed',1),('batch_size',4),('lr',1e-3)]:
            bad=deepcopy(cfg);bad['training'][key]=value
            with self.assertRaises(ValueError):validate_config(bad)
        load_config(ROOT/'configs/mostafa_ab_rgb448.yaml')


if __name__ == '__main__':
    unittest.main()
