"""CPU-only centered policy contracts; fixtures are not pretrained/GPU evidence."""
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F
from torch import nn

from config import experiment_settings, load_config, validate_config
from engine import read_checkpoint, runtime_source_sha256
from models import build_segmenter
from models.dwt import haar_dwt
from models.wavelet_synthesis import WaveletSynthesisSegmenter, image_band_inputs
from models.wavelet_hf28 import WaveletHF28Segmenter, ARCHITECTURES as HF28
from models.wavelet_centered import (ARCHITECTURES, HF_INPUT_POLICY, NORMALIZATION_POLICY,
                                     canonical_reference_config, centered_image_band_inputs)

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_PROTOCOL_HASHES = {'wavelet_synthesis_a_cnn_a_early.yaml': 'cb494e647f1e23e6f82ea57e843f4ba82576ad191f6a8031ebb67497662be827', 'wavelet_synthesis_a_cnn_a_late.yaml': '682f0cf32dbf983fef823ed413a9a8c2764b1be4617f7bbe9d8e76ef2e1ae0cc', 'wavelet_synthesis_a_cnn_b_early.yaml': 'c62228640864218222d2e1ce35116449d012931b295b77c40dacf075660bbd6b', 'wavelet_synthesis_a_cnn_b_late.yaml': '985e0d701e517cc77f87ff274022209eef91cd17390a3631570b50c24fc968e1', 'wavelet_synthesis_a_cnn_c_early.yaml': 'ece199ca7d23696fa3002fcc6b3c974a9aa158fd7da970d3ee433878d0e82aa6', 'wavelet_synthesis_a_cnn_c_late.yaml': 'e02eb8469917c516c05b72f1bce424f676f42068e746f5c2f8520e56cf4c6242', 'wavelet_synthesis_b_cnn_a_idwt.yaml': '5113a86230ee98f430f73083bdb2b3c5f87a26f9582ddc40f69f42718611a429', 'wavelet_synthesis_b_cnn_b_idwt.yaml': '88cc82611db19d2f442d7517cecb0a3ab5559797fce8904badd4d334827fac12', 'wavelet_synthesis_b_cnn_c_idwt.yaml': '6d17e9f57468965ecc49243db1f34e60b47e2e9b157bcd7544c3bf3a49f640e4', 'wavelet_synthesis_ll224_early.yaml': 'abd58228201b2f8f4ff7999f24cb609a012a6374a8c1b82e10aaa00340ecc326', 'wavelet_synthesis_ll224_late.yaml': 'c59083d67e7fc5fa35727d97402b65cd2c394ea389db5a7c58c3e41dd576887b', 'wavelet_synthesis_rgb448.yaml': '896436f384ab183fa72734f032bbc423c12943521205b9953a3c4e845901a306', 'wavelet_hf28_cnn_a28_option_a_direct.yaml': '88a0f309bd2d35977153a7e5aa97fcc1212eb78c2b04c2dd379691bbe334cbbd', 'wavelet_hf28_cnn_b28_option_a_direct.yaml': 'a47d2f1b7affc244570d57bba90761dcb8fa6f6a9446585b05040cb8e8dbf565', 'wavelet_hf28_cnn_c28_option_a_direct.yaml': '546347ef48a0c544d0839ffdde70067715d0d5730a3ae6d5a3082ed1ebe16a20'}


def centered_config(aid="a_cnn_a_early"):
    return load_config(ROOT/"configs"/f"wavelet_centered_{aid}.yaml")


class BackboneFixture(nn.Module):
    """Distinct differentiable spatial maps, no pretrained representation."""
    def __init__(self):
        super().__init__()
        self.out_channels, self.patch_size = [768]*4, 16
        self.base = nn.Parameter(torch.linspace(-.6,.8,768*3).reshape(768,3,1,1),requires_grad=False)
        self.adapter = nn.Parameter(torch.zeros_like(self.base))
        self.last_input = self.last_outputs = None
        self.calls = 0

    def forward(self,image):
        self.calls += 1
        self.last_input = image.detach().clone()
        grid = F.conv2d(F.avg_pool2d(image,16,16),self.base+self.adapter)
        result = tuple(grid*(i+1)+i/19 for i in range(4))
        self.last_outputs = tuple(x.detach().clone() for x in result)
        return result

    def metadata(self):
        return {"test_fixture":True,"checkpoint":{"test_fixture":True},
                "normalization":{"mean":[.485,.456,.406],"std":[.229,.224,.225]}}


class CenteredContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_exact12_configs_and_reference_recipes(self):
        self.assertEqual(len(ARCHITECTURES),12)
        for aid in ARCHITECTURES:
            config = centered_config(aid)
            old = load_config(ROOT/"configs"/f"{'wavelet_hf28' if aid in HF28 else 'wavelet_synthesis'}_{aid}.yaml")
            self.assertEqual(canonical_reference_config(config),old)
            self.assertNotEqual(experiment_settings(config),experiment_settings(old))
            self.assertEqual((config["training"]["seed"],config["training"]["epochs"],config["training"]["batch_size"]),(0,200,8))

    def test_historical_all15_protocol_hashes_unchanged(self):
        self.assertEqual(len(HISTORICAL_PROTOCOL_HASHES),15)
        for name,expected in HISTORICAL_PROTOCOL_HASHES.items():
            config = load_config(ROOT/"configs"/name)
            settings = experiment_settings(config)
            self.assertNotIn("hf_input_policy",settings)
            actual = hashlib.sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            self.assertEqual(actual,expected,name)

    def test_wrong_policy_architecture_seed_and_recipe_reject(self):
        original = centered_config()
        for key,value in (("hf_input_policy","canonical_hf01_v1"),("hf_input_policy","raw_over2"),
                          ("normalization_policy","canonical_allbands01_v1"),("architecture_id","rgb448"),
                          ("architecture_id","ll224_late"),("study_version","wavelet_synthesis_v1")):
            config=deepcopy(original);config[key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate_config(config)
        for key,value in (("seed",1),("epochs",199),("batch_size",4),("precision","fp32")):
            config=deepcopy(original);config["training"][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate_config(config)

    def test_center_direct_raw_FP32_LL_equal_and_invalid_zero(self):
        image=torch.rand(2,3,448,448,generator=torch.Generator().manual_seed(31))
        valid=torch.ones(2,448,448,dtype=torch.bool);valid[:,:17]=False;valid[1,:,431:]=False
        low,high=centered_image_band_inputs(image,valid)
        old_low,old_high=image_band_inputs(image,valid)
        self.assertTrue(torch.equal(low,old_low))
        raw=haar_dwt(2*(image*valid[:,None])-1)
        support=F.avg_pool2d(valid[:,None].float(),2,2)==1
        for band,coefficient,canonical in zip(high,raw[1:],old_high):
            self.assertEqual(band.dtype,torch.float32)
            self.assertTrue(torch.equal(band,coefficient.masked_fill(~support,0)/4))
            self.assertTrue(torch.equal(canonical,coefficient.masked_fill(~support,0)/4+.5))
            self.assertTrue(bool((band.masked_select(~support.expand_as(band))==0).all()))
            self.assertLessEqual(float(band.abs().max()),.5000001)

    def test_premature_reduced_precision_canvas_rejects(self):
        for dtype in (torch.bfloat16,torch.float16,torch.float64):
            with self.subTest(dtype=dtype),self.assertRaises(ValueError):
                centered_image_band_inputs(torch.zeros(1,3,448,448,dtype=dtype))

    def test_every12_fresh_state_keys_weights_counts_and_RNG_equal(self):
        for aid in ARCHITECTURES:
            config=centered_config(aid);reference=canonical_reference_config(config)
            cls=WaveletHF28Segmenter if aid in HF28 else WaveletSynthesisSegmenter
            before=torch.get_rng_state().clone()
            old=cls(reference,BackboneFixture());new=build_segmenter(config,BackboneFixture())
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            self.assertEqual(list(old.state_dict()),list(new.state_dict()))
            for name,value in old.state_dict().items():self.assertTrue(torch.equal(value,new.state_dict()[name]),aid+name)
            self.assertEqual(old.component_parameter_counts(),new.component_parameter_counts())
            self.assertNotIn("hf_input_policy",old.metadata())
            self.assertEqual(new.metadata()["hf_input_policy"],HF_INPUT_POLICY)
            self.assertEqual(new.metadata()["normalization_policy"],NORMALIZATION_POLICY)
            self.assertEqual(new.metadata()["preprocessing"]["hf_invalid"],"raw coefficient zero -> centered neutral 0")
            del old,new;gc.collect()

    def test_real_LL_forward_parity_geometry_and_first_input_dtype(self):
        image=torch.rand(1,3,448,448,generator=torch.Generator().manual_seed(71))
        valid=torch.ones(1,448,448,dtype=torch.bool);valid[:,:17]=False
        for aid,grid in (("a_cnn_a_early",14),("cnn_a28_option_a_direct",28)):
            config=centered_config(aid);reference=canonical_reference_config(config)
            cls=WaveletHF28Segmenter if aid in HF28 else WaveletSynthesisSegmenter
            old=cls(reference,BackboneFixture()).eval();new=build_segmenter(config,BackboneFixture()).eval()
            calls=[];hook=new.detail_encoder.shared.stem[0].register_forward_pre_hook(lambda _,args:calls.append(args[0]))
            with torch.inference_mode():old(image,valid);result=new(image,valid)
            hook.remove()
            self.assertEqual(tuple(result.shape),(1,1,448,448));self.assertEqual(len(calls),3)
            self.assertTrue(all(x.dtype==torch.float32 and x.shape==(1,3,224,224) for x in calls))
            self.assertTrue(torch.equal(old.backbone.last_input,new.backbone.last_input))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(old.backbone.last_outputs,new.backbone.last_outputs)))
            self.assertEqual(new.backbone.calls,1)
            self.assertTrue(all(x==[256,grid,grid] for x in new.last_grids["detail_native"]))
            self.assertTrue(all(x==[256,28,28] for x in new.last_grids["decoder_inputs"]))
            del old,new,result;gc.collect()

    def test_all_band_outputs_and_LoRA_gradient_base_frozen(self):
        model=build_segmenter(centered_config(),BackboneFixture()).train()
        outputs=[]
        def capture(_,args,result):
            for value in result:value.retain_grad()
            outputs.extend(result)
        hook=model.detail_encoder.register_forward_hook(capture)
        image=torch.rand(1,3,448,448,generator=torch.Generator().manual_seed(91))
        base=model.backbone.base.detach().clone()
        model(image).square().mean().backward();hook.remove()
        self.assertEqual(len(outputs),3)
        for value in outputs:
            self.assertTrue(bool(torch.isfinite(value.grad).all()));self.assertGreater(float(value.grad.abs().sum()),0)
        self.assertIsNone(model.backbone.base.grad);self.assertTrue(torch.equal(base,model.backbone.base))
        self.assertGreater(float(model.backbone.adapter.grad.abs().sum()),0)

    def test_bidirectional_policy_architecture_and_source_checkpoint_guards_without_config(self):
        config=centered_config();reference=canonical_reference_config(config)
        model=build_segmenter(config,BackboneFixture());old=WaveletSynthesisSegmenter(reference,BackboneFixture())
        state=dict(format_version=3,config=config,model=model.state_dict(),model_metadata=model.metadata(),runtime_source_sha256=runtime_source_sha256())
        read_checkpoint("unused",model,state=state)
        for container,key,value in (("model_metadata","hf_input_policy","canonical_hf01_v1"),("config","hf_input_policy","canonical_hf01_v1"),
                                    ("model_metadata","architecture_id","a_cnn_b_early"),("config","normalization_policy","canonical_allbands01_v1")):
            changed=deepcopy(state);changed[container][key]=value
            with self.subTest(container=container,key=key),self.assertRaises(ValueError):read_checkpoint("unused",model,state=changed)
        changed=dict(state);changed["runtime_source_sha256"]="0"*64
        with self.assertRaises(ValueError):read_checkpoint("unused",model,state=changed)
        with self.assertRaises(ValueError):read_checkpoint("unused",old,state=state)
        canonical=dict(format_version=3,config=reference,model=old.state_dict(),model_metadata=old.metadata(),runtime_source_sha256=runtime_source_sha256())
        with self.assertRaises(ValueError):read_checkpoint("unused",model,state=canonical)


if __name__=="__main__":unittest.main()
