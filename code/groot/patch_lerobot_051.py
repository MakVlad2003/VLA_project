"""Apply GR00T/Transformers 5 compatibility changes to an isolated LeRobot copy."""
import argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('package_dir', type=Path, help='Directory containing the isolated lerobot package')
a = p.parse_args()
root = a.package_dir / 'lerobot/policies/groot'


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(new) == 1:
        return
    if text.count(old) != 1:
        raise RuntimeError(f'Unexpected file contents: {path}')
    path.write_text(text.replace(old, new))


replace_once(
    root / 'groot_n1.py',
    'config = AutoConfig.from_pretrained(str(cache_dir), trust_remote_code=True)\n        self.eagle_model',
    'config = AutoConfig.from_pretrained(str(cache_dir), trust_remote_code=True)\n'
    '        config._attn_implementation = "sdpa"\n'
    '        config.text_config._attn_implementation = "sdpa"\n'
    '        config.vision_config._attn_implementation = "sdpa"\n'
    '        self.eagle_model',
)
replace_once(
    root / 'eagle2_hg_model/modeling_eagle2_5_vl.py',
    'config.vision_config._attn_implementation = "flash_attention_2"',
    'config.vision_config._attn_implementation = "sdpa"',
)
replace_once(
    root / 'eagle2_hg_model/processing_eagle2_5_vl.py',
    'images=[image_list[idx_in_list]],\n                        videos=None,',
    'images=[image_list[idx_in_list]],\n                        videos=None,\n                        return_tensors="pt",',
)
replace_once(
    root / 'action_head/flow_matching_action_head.py',
    'self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)',
    'self.beta_dist = Beta(torch.tensor(config.noise_beta_alpha, dtype=torch.float32, device="cpu"), '
    'torch.tensor(config.noise_beta_beta, dtype=torch.float32, device="cpu"))',
)

replace_once(
    root / 'groot_n1.py',
    'self.compute_dtype = config.compute_dtype\n\n    def validate_inputs',
    'self.compute_dtype = config.compute_dtype\n        self.post_init()\n\n    def validate_inputs',
)

print('Compatibility changes applied to', root)
