"""共享 checkpoint / tokenizer / 数据加载原语（dev 只读诊断复用）。

行为与原各脚本内联定义逐字一致；仅消除重复。依赖 model 与 data_prepare，
因此使用方需在 repo 根目录下以 PYTHONPATH=. 运行（所有 in-repo 诊断脚本本就如此）。
"""
import json; import torch; from model import MultimodalJEPA; from model.config import config_from_checkpoint
from data_prepare.hf_datasets import LLaDATokenizer, SigLIPTokenizer, mixture_iterator, real_batch_fn
from data_prepare.synthetic import CharTokenizer
def load_blob(path):
    return torch.load(path, map_location='cpu', weights_only=False)
def restore_tok(blob):
    meta = blob.get('tokenizer_meta') or {}
    if meta.get('type') == 'llada':
        return LLaDATokenizer(meta['model'])
    if meta.get('type') == 'siglip_text':
        return SigLIPTokenizer(meta['model'], mask_id=meta.get('mask_id', 4))
    if meta.get('type') == 'char':
        return CharTokenizer.from_itos(meta['itos'])
    return None
def text_content_mask(ids, tokenizer, pad_id):
    valid = ids != pad_id; hf_tok = getattr(tokenizer, 'tok', None); special = set(getattr(hf_tok, 'all_special_ids', []) or [])
    special.update({int(pad_id), int(tokenizer.mask_id)})
    if not special:
        return valid
    special_ids = torch.tensor(sorted(special), dtype=ids.dtype, device=ids.device); return valid & ~torch.isin(ids, special_ids)
def cfg_dict(blob):
    cfg = blob.get('cfg') or blob.get('config') or blob.get('model_cfg')
    if cfg is None:
        return None
    return cfg.__dict__ if hasattr(cfg, '__dict__') else dict(cfg)
def step_of(blob):
    return blob.get('step') or blob.get('global_step') or blob.get('train_state', {}).get('step')
def build_model(blob, device, *, strict=False, eval_mode=True):
    cfg = config_from_checkpoint(blob['cfg']); tok = restore_tok(blob); model = MultimodalJEPA(cfg, blob['vocab_size']).to(device)
    model.load_state_dict_for_restore(blob['model'], strict=strict); model.restore_missing_targets_from_online(blob['model'])
    if eval_mode:
        model.eval()
    return (cfg, tok, model)
def make_batch_fn(cfg, tok, manifest, batch_size, device, *, seed=42):
    if manifest:
        m = json.load(open(manifest))
        gen = mixture_iterator(m['train'], tok, tok.pad_id, cfg.text_len, cfg.image_size, seed=seed, shuffle_buffer=2000)
        return (real_batch_fn(gen, batch_size, device), tok)
    from data_prepare.synthetic import build_dataset, synthetic_batch_fn
    images, caption_ids, _, tok2 = build_dataset(batch_size * 2, cfg.image_size, cfg.text_len, seed=seed)
    return (synthetic_batch_fn(images, caption_ids, batch_size, device), tok2)
