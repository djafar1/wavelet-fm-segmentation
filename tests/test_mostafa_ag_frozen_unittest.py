"""Standard-library test runner for frozen A-G and the actual DINO wrapper."""
from copy import deepcopy
from pathlib import Path
import unittest
import torch
from config import load_config, validate_config
from models.backbone import Backbone
from models.feature_segmenter import initialization_stream

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('A_rgb448', 'B_rgb224', 'C_ll_only', 'D_early_raw9',
        'E_early_energy3', 'F_late_raw9', 'G_late_energy3')


class FrozenAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_seven_exact_recipes_and_rejection_of_other_changes(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                old = load_config(ROOT/'configs'/f'mostafa_direct_hf_{arm}.yaml')
                new = load_config(ROOT/'configs'/f'mostafa_direct_hf_frozen_{arm}.yaml')
                self.assertEqual({k for k in new if new[k] != old[k]}, {'study_version', 'adapter'})
                for original, adapter in [(old, 'none'), (new, 'lora')]:
                    bad = deepcopy(original); bad['adapter'] = adapter
                    with self.assertRaises(ValueError): validate_config(bad)
                for key, value in [('batch_size', 4), ('epochs', 199), ('lr', 1e-4)]:
                    bad = deepcopy(new); bad['training'][key] = value
                    with self.assertRaises(ValueError): validate_config(bad)

    def test_actual_small_dino_no_grad_and_initial_zero_lora_parity(self):
        with initialization_stream(0, 11):
            frozen = Backbone.for_test(adapter='none')
        with initialization_stream(0, 11):
            reference = Backbone.for_test(adapter='lora')
        self.assertFalse(any('lora_' in n for n, _ in frozen.named_parameters()))
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
        image = torch.rand(2, 3, 32, 48, requires_grad=True)
        frozen.train(); self.assertFalse(frozen.encoder.training)
        features = frozen(image)
        with torch.no_grad(): ref = reference.eval()(image)
        for x, y in zip(features, ref):
            self.assertTrue(torch.equal(x, y))
            self.assertFalse(x.requires_grad); self.assertIsNone(x.grad_fn)
        before = {k: v.clone() for k, v in frozen.state_dict().items()}
        head = torch.nn.Conv2d(frozen.out_channels[-1], 1, 1)
        opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
        head(features[-1]).square().mean().backward(); opt.step()
        self.assertIsNotNone(head.weight.grad); self.assertIsNone(image.grad)
        self.assertTrue(all(p.grad is None for p in frozen.parameters()))
        self.assertTrue(all(torch.equal(before[k], v) for k, v in frozen.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
