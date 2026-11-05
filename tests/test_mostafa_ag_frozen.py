"""Frozen A-G dispatch/recipe checks; genuine CUDA admission is separate."""
from copy import deepcopy
from pathlib import Path

import pytest
from config import load_config, validate_config


ROOT = Path(__file__).resolve().parents[1]
ARMS = ('A_rgb448', 'B_rgb224', 'C_ll_only', 'D_early_raw9',
        'E_early_energy3', 'F_late_raw9', 'G_late_energy3')


@pytest.mark.parametrize('arm', ARMS)
def test_frozen_mode_changes_only_explicit_adaptation_identity(arm):
    original = load_config(ROOT/'configs'/f'mostafa_direct_hf_{arm}.yaml')
    frozen = deepcopy(original)
    frozen.update(study_version='mostafa_direct_hf_ag_frozen_v1', adapter='none')
    validate_config(frozen)
    assert {key for key in frozen if frozen[key] != original[key]} == {'study_version', 'adapter'}
    wrong = deepcopy(frozen)
    wrong['adapter'] = 'lora'
    with pytest.raises(ValueError, match='adaptation'):
        validate_config(wrong)
    wrong = deepcopy(original)
    wrong['adapter'] = 'none'
    with pytest.raises(ValueError, match='adaptation'):
        validate_config(wrong)
    for key, value in [('batch_size', 4), ('epochs', 199), ('lr', 1e-4)]:
        wrong = deepcopy(frozen)
        wrong['training'][key] = value
        with pytest.raises(ValueError):
            validate_config(wrong)
