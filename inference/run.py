"""推理：加载 checkpoint，在 Z 内做「文本 → 图像 / 图像 → 文本」的往返。

用法：
    .venv/bin/python -m inference.run --ckpt runs/mjepa.pt --text "redcircleleft"
    .venv/bin/python -m inference.run --ckpt runs/mjepa.pt --image-npy out.npy
"""

import argparse

import numpy as np
import torch

from data_prepare.synthetic import CharTokenizer
from model import MultimodalJEPA
from model.config import config_from_checkpoint
from model.flow import cached_projection, euler_sample
from model.image_recon import denormalize_image
from training.losses import mask_patches, block_mask_patches


def _model_device_dtype(model):
    """返回在线参数的 device 与浮点 dtype（CUDA 推理可能为 bf16）。"""
    param = next(model.parameters())
    return param.device, param.dtype


def prepare_image(model, image):
    """把 numpy/tensor 图像校验并转换到模型的 device/dtype。

    支持单张 ``[C,H,W]`` 或 batch ``[B,C,H,W]``；H/W 必须与 cfg.image_size
    一致。文本 id 是 long，不能走这个浮点转换。
    """
    if not torch.is_tensor(image):
        image = torch.from_numpy(np.asarray(image))
    if image.ndim == 3:
        image = image.unsqueeze(0)
    cfg = model.cfg
    expected = (cfg.image_channels, cfg.image_size, cfg.image_size)
    if image.ndim != 4 or tuple(image.shape[1:]) != expected:
        raise ValueError(
            f"图像 shape 必须为 [B,{cfg.image_channels},{cfg.image_size},{cfg.image_size}]，"
            f"实际为 {tuple(image.shape)}"
        )
    device, dtype = _model_device_dtype(model)
    return image.to(device=device, dtype=dtype)


@torch.no_grad()
def encode_image(model, image):
    """图像 [B,C,H,W] → 潜 token Z [B,L,d]。"""
    image = prepare_image(model, image)
    tokens, valid = model.image_online(image)
    return tokens, valid


@torch.no_grad()
def encode_text(model, ids, pad_id=None):
    """文本 id [B,L] → 潜 token Z [B,L,d]，并返回有效位；不做训练主路径池化。"""
    tokens, valid = model.text_online(ids, pad_id=pad_id)
    return tokens, valid


@torch.no_grad()
def text_to_image(model, ids, pad_id=None):
    """文本 id → 共享 Z → 图像 [B,C,H,W]。"""
    z, valid = encode_text(model, ids, pad_id=pad_id)
    return denormalize_image(model.cfg, model.image_decoder(z, valid=valid), clamp=True)


@torch.no_grad()
def image_to_text(model, image):
    """图像 → 共享 Z → 文本 id [B,L]。"""
    z, valid = encode_image(model, image)
    return model.text_decoder(z, valid=valid).argmax(-1)


def sample_logits(logits, temperature=1.0):
    """温度采样：temperature<=0 退化为 argmax；否则 softmax(logits/T) + multinomial（§4.2(f)）。"""
    if temperature <= 0:
        return logits.argmax(-1)
    V = logits.size(-1)
    probs = torch.softmax(logits.reshape(-1, V) / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).reshape(logits.shape[:-1])


@torch.no_grad()
def generate_text(model, n_samples, n_steps, temperature=1.0, solver="euler"):
    """无条件生成文本：噪声 →（软投影）采样 → 文本采样（§4.1.4 + §4.1.7 + §4.2(f)）。"""
    if model.velocity is None:
        raise ValueError("该模型未启用 Flow（flow_enabled=False），无法生成。")
    device, dtype = _model_device_dtype(model)
    z_0 = torch.randn(n_samples, model.cfg.text_max_len, model.dim, device=device, dtype=dtype)
    cache = getattr(model, "_flow_projection_cache", None)
    if cache is None:
        cache = {}
        model._flow_projection_cache = cache
    proj = cached_projection(cache, model.text_decoder, model.text_decoder.head.weight)
    z_1 = euler_sample(model.velocity, z_0, n_steps, projection=proj, solver=solver)
    return sample_logits(model.text_decoder(z_1), temperature)  # [n, L]


@torch.no_grad()
def generate_image(model, n_samples, n_steps, solver="euler"):
    """无条件生成图像：噪声 →（软投影）采样 → 图像（§4.1.4 + §4.1.7）。"""
    if model.velocity is None:
        raise ValueError("该模型未启用 Flow（flow_enabled=False），无法生成。")
    device, dtype = _model_device_dtype(model)
    z_0 = torch.randn(n_samples, model.cfg.n_patches, model.dim, device=device, dtype=dtype)
    cache = getattr(model, "_flow_projection_cache", None)
    if cache is None:
        cache = {}
        model._flow_projection_cache = cache
    proj = cached_projection(cache, model.image_decoder, model.image_decoder.head.weight)
    z_1 = euler_sample(model.velocity, z_0, n_steps, projection=proj, solver=solver)
    return denormalize_image(model.cfg, model.image_decoder(z_1), clamp=True)


@torch.no_grad()
def conditional_generate(model, source, n_steps, *, modality, pad_id=None,
                         solver="euler", temperature=1.0):
    """从源模态编码 c，条件生成另一模态。

    ``modality="text"`` 时 source 为文本 id，生成图像；``modality="image"``
    时 source 为图像张量/numpy，生成文本 id。返回值与对应无条件生成一致。
    """
    if model.velocity is None:
        raise ValueError("该模型未启用 Flow，无法条件生成。")
    if modality == "text":
        ids = source.long()
        c, source_valid = encode_text(model, ids, pad_id=pad_id)
        target = "image"
        target_len = model.cfg.n_patches
    elif modality == "image":
        c, source_valid = encode_image(model, source)
        target = "text"
        target_len = model.cfg.text_max_len
    else:
        raise ValueError("modality 必须为 text 或 image")
    device, dtype = _model_device_dtype(model)
    z_0 = torch.randn(c.size(0), target_len, model.dim, device=device, dtype=dtype)
    decoder = model.image_decoder if target == "image" else model.text_decoder
    cache = getattr(model, "_flow_projection_cache", None)
    if cache is None:
        cache = {}
        model._flow_projection_cache = cache
    proj = cached_projection(cache, decoder, decoder.head.weight)
    z_1 = euler_sample(model.velocity, z_0, n_steps,
                       projection=proj, solver=solver, c=c, source_valid=source_valid)
    if target == "image":
        return denormalize_image(model.cfg, model.image_decoder(z_1), clamp=True)
    return sample_logits(model.text_decoder(z_1), temperature)


@torch.no_grad()
def predict_masked_image(model, image, mask_ratio, block_mask=False):
    """JEPA 潜预测补全图像（math.md §2.2 / §3.2）：掩掉一部分 patch → 预测器补被掩位置 → 解码。

    对齐训练侧 forward_losses（losses.py L437–495）：干净编码提供可见位置的真实表征，
    掩码编码（被掩位置→mask_token 过主干）进预测器，被掩位置用预测替换。

    推理不走 forward_losses、不调用 memory_bank.observe，故 M̄ 不写入、不被污染（M4）。
    M̄ 只应观察「干净内容 token」的表征（见思考结论）；本函数满足此契约。

    返回 (completed_image [B,C,H,W], mask [B,N] bool，True=被掩)。
    """
    cfg = model.cfg
    image = prepare_image(model, image)
    device = image.device
    B = image.size(0)
    n_patches = cfg.n_patches
    img_tokens, valid_i = model.image_online(image)
    mask = (block_mask_patches(B, n_patches, mask_ratio, device) if block_mask
            else mask_patches(B, n_patches, mask_ratio, device))   # [B,N] bool
    img_ctx, _ = model.image_online(image, mask=mask)
    img_pred = model.predictor(img_ctx)
    # 被掩位置→预测；可见位置→保留干净编码（预测器在掩码上下文上对可见位的输出不可靠）
    z_complete = torch.where(mask.unsqueeze(-1), img_pred, img_tokens)
    decoded = model.image_decoder(z_complete, valid=valid_i)
    return denormalize_image(cfg, decoded, clamp=True), mask


@torch.no_grad()
def predict_masked_text(model, ids, pad_id, mask_id, mask_ratio):
    """JEPA 潜预测补全文本；返回 (completed_ids [B,L], mask [B,L] bool，True=被掩)。

    pad 位置不参与掩码（保持 pad_id），避免把 padding 当作可预测内容引入噪声。
    同 predict_masked_image：不触发 M̄ observe。
    """
    device = ids.device
    B, L = ids.shape
    txt_tokens, valid_t = model.text_online(ids, pad_id=pad_id)
    rand = torch.rand(B, L, device=device)
    mask = (rand < mask_ratio) & (ids != pad_id)                   # pad 位不掩
    txt_masked = ids.clone()
    txt_masked[mask] = mask_id
    txt_ctx, _ = model.text_online(txt_masked, pad_id=pad_id)
    txt_pred = model.predictor(txt_ctx)
    z_complete = torch.where(mask.unsqueeze(-1), txt_pred, txt_tokens)
    logits = model.text_decoder(z_complete, valid=valid_t)
    return logits.argmax(-1), mask


def load_checkpoint(path, device):
    """从 training.train --save 落盘的 checkpoint 恢复 (model, cfg, tokenizer)。

    推理只走在线编码器 + 解码器 + 速度场，故加载后：
      1. 删除 EMA 目标编码器（share_trunk 下 3.06B），释放约一半参数显存；
      2. CUDA 下把权重转 bf16，进一步减半显存并利用 Tensor Core 提速。
    """
    # 先加载到 CPU：checkpoint 含优化器状态，直接 map_location=cuda 会在删除
    # target/anchor 前额外占用大量显存。只取模型/cfg 后再把在线部分移到 CUDA。
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_checkpoint(blob["cfg"])
    model = MultimodalJEPA(cfg, blob["vocab_size"])
    model.load_state_dict_for_restore(blob["model"])
    tokenizer = _restore_tokenizer(blob)
    from model.config import validate_tokenizer_frontend
    validate_tokenizer_frontend(cfg, tokenizer)
    model.eval()
    # 推理只使用在线编码器、解码器和 velocity；EMA target 与冻结 anchor 均不参与。
    for attr in ("image_target", "text_target", "shared_target",
                 "anchor_image", "anchor_text"):
        if getattr(model, attr, None) is not None:
            delattr(model, attr)
    model = model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else None)
    return model, cfg, tokenizer


def _restore_tokenizer(blob):
    """按 tokenizer_meta 重建词表；兼容旧 checkpoint 的 vocab_itos 字段。"""
    meta = blob.get("tokenizer_meta")
    if meta and meta.get("type") == "llada":
        from data_prepare.hf_datasets import LLaDATokenizer

        return LLaDATokenizer(meta["model"])
    if meta and meta.get("type") == "siglip_text":
        from data_prepare.hf_datasets import SigLIPTokenizer

        return SigLIPTokenizer(meta["model"], mask_id=meta.get("mask_id", 4))
    if meta and meta.get("type") == "char" and meta.get("itos"):
        return CharTokenizer.from_itos(meta["itos"])
    itos = blob.get("vocab_itos")
    return CharTokenizer.from_itos(itos) if itos else None


def compile_for_inference(model, enabled):
    """CUDA 下用 torch.compile 优化推理主干。

    - velocity：Flow 采样循环里反复调用，用 mode="reduce-overhead"（内部走 CUDA Graph
      缓存静态图）消除每步的 kernel launch 开销；
    - 两个 decoder：单次调用，用默认 mode 做算子融合。
    含 graph break 的模块（如 SSM 的并行扫描）自动回落 eager，不影响正确性。
    """
    if not (enabled and hasattr(torch, "compile")):
        return
    if model.velocity is not None:
        model.velocity = torch.compile(model.velocity, mode="reduce-overhead")
    model.image_decoder = torch.compile(model.image_decoder)
    model.text_decoder = torch.compile(model.text_decoder)


def solver_hint(n_steps, solver):
    """按采样步数给 ODE 求解器建议（§4.1.4 的工程权衡）。

    二阶方法（heun/midpoint）每步评估两次速度场、成本 ×2，仅在低步数下换来的
    误差收益值得；步数一多，一阶 Euler 的截断误差已足够小，二阶只白耗算力。
    """
    if n_steps <= 8:
        rec, why = "heun", "步数少时二阶方法同步数误差明显更小"
    elif n_steps <= 20:
        rec, why = "euler", "中等步数下一阶精度已够，二阶 ×2 成本不划算"
    else:
        rec, why = "euler", "步数足够多时一阶精度已充分，勿用二阶浪费算力"
    return rec, why


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--text", type=str, default="")          # 文本 → 图像
    parser.add_argument("--image-npy", type=str, default="")     # 图像 → 文本
    parser.add_argument("--out", type=str, default="")           # 生成的图像存成 .npy
    parser.add_argument("--generate-text", type=int, default=0, metavar="N")    # 无条件生成 N 条文本
    parser.add_argument("--generate-image", type=int, default=0, metavar="N")   # 无条件生成 N 张图像
    parser.add_argument("--flow-steps", type=int, default=0)     # 采样步数；0 用 cfg.flow_steps
    parser.add_argument("--solver", type=str, default="euler", choices=("euler", "midpoint", "heun"))  # ODE 积分器（§4.1.4）
    parser.add_argument("--temperature", type=float, default=1.0)  # 文本生成温度；<=0 退化 argmax
    parser.add_argument("--predict-masked-image", type=str, default="")   # 给定图像 .npy，JEPA mask 补全
    parser.add_argument("--predict-masked-text", type=str, default="")    # 给定文本，JEPA mask 补全
    parser.add_argument("--mask-ratio", type=float, default=0.0)  # 0→用 cfg.mask_ratio
    parser.add_argument("--block-mask", action="store_true")      # I-JEPA 式块掩码（默认随机）
    parser.add_argument("--compile", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)  # None=auto：CUDA 自动开 torch.compile
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    use_compile = args.compile if args.compile is not None else (device.type == "cuda")
    compile_for_inference(model, use_compile)
    print(f"device: {device} | dim={cfg.dim} depth={cfg.depth} latent_len={cfg.text_len} "
          f"| compile={use_compile}")

    gen_steps = args.flow_steps or cfg.flow_steps
    if args.generate_text or args.generate_image:
        rec, why = solver_hint(gen_steps, args.solver)
        if rec != args.solver:
            print(f"[提示] flow_steps={gen_steps} → 推荐 --solver {rec}（{why}）；当前为 {args.solver}。")

    if args.text:
        if tokenizer is None:
            raise ValueError("该 checkpoint 未保存字符词表，无法把文本编码成 id。")
        ids = torch.tensor([tokenizer.encode(args.text, cfg.text_len)], device=device)
        image = text_to_image(model, ids, pad_id=tokenizer.pad_id)[0].cpu().numpy()
        print(f"文本 → 图像: {args.text!r} -> shape {image.shape}, "
              f"range [{image.min():.2f}, {image.max():.2f}]")
        if args.out:
            np.save(args.out, image)
            print(f"已保存: {args.out}")

    if args.image_npy:
        if tokenizer is None:
            raise ValueError("该 checkpoint 未保存字符词表，无法解码出文本。")
        arr = np.load(args.image_npy).astype(np.float32)
        image = prepare_image(model, arr)
        ids = image_to_text(model, image)
        print(f"图像 → 文本: {tokenizer.decode(ids[0].tolist())!r}")

    if args.generate_text:
        if tokenizer is None:
            raise ValueError("该 checkpoint 未保存字符词表，无法解码出文本。")
        ids = generate_text(model, args.generate_text, gen_steps, args.temperature, solver=args.solver)
        for i, row in enumerate(ids):
            print(f"生成文本[{i}]: {tokenizer.decode(row.tolist())!r}")

    if args.generate_image:
        images = generate_image(model, args.generate_image, gen_steps, solver=args.solver)
        for i, img in enumerate(images):
            arr = img.cpu().numpy()
            print(f"生成图像[{i}]: shape {arr.shape}, range [{arr.min():.2f}, {arr.max():.2f}]")
            if args.out:
                np.save(f"{args.out}_{i}.npy", arr)
                print(f"已保存: {args.out}_{i}.npy")

    mr = args.mask_ratio or cfg.mask_ratio
    if args.predict_masked_image:
        arr = np.load(args.predict_masked_image).astype(np.float32)
        image = prepare_image(model, arr)
        completed, mask = predict_masked_image(model, image, mr, block_mask=args.block_mask)
        comp = completed[0].cpu().numpy()
        print(f"图像 mask 补全: mask_ratio={mr:.2f} block={args.block_mask} "
              f"掩去 {int(mask.sum().item())}/{mask.numel()} patch")
        print(f"  原图 range [{arr.min():.2f},{arr.max():.2f}] → 补全 range [{comp.min():.2f},{comp.max():.2f}]")
        if args.out:
            np.save(args.out, comp)
            print(f"已保存: {args.out}")

    if args.predict_masked_text:
        if tokenizer is None:
            raise ValueError("该 checkpoint 未保存字符词表，无法补全文本。")
        ids = torch.tensor([tokenizer.encode(args.predict_masked_text, cfg.text_len)], device=device)
        completed, mask = predict_masked_text(
            model, ids, tokenizer.pad_id, tokenizer.mask_id, mr)
        comp = tokenizer.decode(completed[0].tolist())
        print(f"文本 mask 补全: mask_ratio={mr:.2f} 掩去 {int(mask.sum().item())}/{mask.numel()} 字符")
        print(f"  原文: {args.predict_masked_text!r}")
        print(f"  补全: {comp!r}")


if __name__ == "__main__":
    main()
