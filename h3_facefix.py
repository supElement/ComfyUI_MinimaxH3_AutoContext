"""h3_facefix.py — H3 高分辨率局部人脸修复 (逐帧稳定裁剪 v4, SeC-4B 多人支持)

v4 变更:
- 新增内置 SeC-4B 引擎加载 (sec_engine/ 子目录, 随本扩展发布, 无外部节点依赖):
  load_sec_model / unload_sec_model / list_sec_models / sec_track_identities。
- sec_track_identities: YOLO 多框检测 → SeC-4B 逐身份跨帧追踪 → 每个身份一条
  逐帧紧致 bbox 轨迹 (解决多人面部交叉 / 人物离场回归的归因)。
- 原有全部接口保留 (face_split_blocks / token_blocks / 检测 / 羽化 / 编码等)。

v4.1 变更 (日志分级):
- 新增共享日志函数, 供全部 H3 节点复用:
    log  = 主干信息 (每节点入口/出口/关键摘要, 始终输出)
    vlog = 逐子轨/逐块/逐镜头调试 (仅 _VERBOSE=True 时输出)
    warn = 警告 (始终输出, 黄色)
- 需要排查问题时, 把本文件顶部 _VERBOSE 改为 True 即可, 无需改任何节点代码。
"""
import gc
import json
import os
import re
import shutil
import struct
import tempfile
import numpy as np
import torch
import folder_paths

try:
    import comfy.utils
    import comfy.model_management
    _HAS_COMFY = True
    _INTERRUPT_EXC = comfy.model_management.InterruptProcessingException
except ImportError:
    _HAS_COMFY = False
    _INTERRUPT_EXC = None

_VERBOSE = False   # debug


def _check_interrupt():
    """ComfyUI 队列取消检查点: 用户点'取消当前队列'后, 下一次调用抛 InterruptProcessingException。
    SeC 追踪是引擎内部的长推理循环, ComfyUI 只在节点边界或显式检查点感知取消 — 本函数即检查点。"""
    if _HAS_COMFY:
        comfy.model_management.throw_exception_if_processing_interrupted()


def _is_interrupt(e):
    """判断异常是否为用户取消 (非 ComfyUI 环境恒为 False)。"""
    return _INTERRUPT_EXC is not None and isinstance(e, _INTERRUPT_EXC)

def log(*args, **kwargs):
    """主干信息: 每节点入口/出口摘要、关键统计 — 始终输出。"""
    print(*args, **kwargs)


def vlog(*args, **kwargs):
    """逐子轨 / 逐块 / 逐镜头 / 逐条缓存条目的调试细节 — 仅 _VERBOSE=True。"""
    if _VERBOSE:
        print(*args, **kwargs)


def warn(*args, **kwargs):
    """警告 / 异常但可继续的情形 — 始终输出, 黄色。"""
    print("\033[33m" + " ".join(str(a) for a in args) + "\033[0m", **kwargs)


SPATIAL_COMPRESSION = 16
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
AUDIO_LATENTS_PER_SEC = 40


# ================= x0 规范化 (兼容保留) =================
def normalize_x0(model, x0, samples=None):
    if x0 is None:
        return None
    try:
        if getattr(x0, "is_nested", False):
            return x0
        x0 = x0.detach().clone()
        if samples is not None and getattr(samples, "is_nested", False):
            latent_shapes = [t.shape for t in samples.unbind()]
            try:
                import comfy.nested_tensor
                import comfy.utils
                x0 = comfy.nested_tensor.NestedTensor(
                    comfy.utils.unpack_latents(x0, latent_shapes))
            except Exception:
                return None
        try:
            x0 = model.model.process_latent_out(x0.cpu())
        except Exception:
            pass
        return x0
    except Exception as e:
        warn(f"[H3-FaceFix] x0 normalization failed: {e}\n[H3-FaceFix] x0 规范化失败: {e}")
        return None


# ================= token ↔ 帧网格 =================
def probe_groups(n_tokens):
    sizes = [FRAME_PER_TOKEN[j % 5] for j in range(n_tokens)]
    starts, c = [], 0
    for s in sizes:
        starts.append(c)
        c += s
    return starts, sizes


def _pixels_for_tokens(n_tokens):
    return sum(FRAME_PER_TOKEN[i % 5] for i in range(max(0, int(n_tokens))))


def decode_probe_frames(vae, v_lat, probe):
    pixels = vae.decode(v_lat[:, :, list(probe)])
    if pixels.dim() == 4:
        pixels = pixels.unsqueeze(1)
    frames = (pixels[0].clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
    return frames


def video_latent_frames(pixel_frames):
    return 2 if pixel_frames <= 5 else ((pixel_frames - 5) // 17) * 5 + 2


def face_split_blocks(seg_sizes, effective_context, expect_tokens=None, boundaries=None, decoded_frames=None):
    if not seg_sizes or not isinstance(seg_sizes, (list, tuple)):
        return None
    ctx_v = video_latent_frames(int(effective_context)) if (effective_context or 0) > 5 else 2
    ctx_v = max(2, ctx_v)
    st = []
    for s in seg_sizes:
        s = int(s)
        if s < 5:
            warn("[H3-FaceFix] split: segment < 5 frames -> fallback\n[H3-FaceFix] 分段账目: 存在 <5 帧的段 → 回退")
            return None
        st.append(video_latent_frames(s))
    blocks, cum = [], 0
    for i, st_i in enumerate(st):
        n_i = 0 if i == 0 else min(ctx_v, st_i - 2)
        c0, c1 = cum, cum + (st_i - n_i)
        blocks.append((c0 - (c0 % 5), c1, _pixels_for_tokens(c0), _pixels_for_tokens(c1)))
        cum = c1
    if expect_tokens is not None and cum != int(expect_tokens):
        warn(f"[H3-FaceFix] split: token accounting {cum} != latent tokens {int(expect_tokens)} -> fallback\n"
             f"[H3-FaceFix] 分段账目: token 账目 {cum} ≠ latent 实际 token 数 {int(expect_tokens)} → 回退")
        return None
    if decoded_frames is not None and blocks[-1][3] != int(decoded_frames):
        warn(f"[H3-FaceFix] split: frames {blocks[-1][3]} != expected {int(decoded_frames)} -> fallback\n"
             f"[H3-FaceFix] 分段账目: 帧数账目 {blocks[-1][3]} ≠ 期望 {int(decoded_frames)} → 回退")
        return None
    if boundaries:
        bnd = [int(x) for x in boundaries]
        if len(bnd) != len(blocks) - 1 or [b[2] for b in blocks[1:]] != bnd:
            warn("[H3-FaceFix] split: boundaries mismatch -> fallback\n[H3-FaceFix] 分段账目: 与 info.boundaries 不一致 → 回退")
            return None
    return blocks


def token_blocks(n_tokens, chunk_tokens=22):
    blocks, k0, keep0 = [], 0, 0
    total = _pixels_for_tokens(int(n_tokens))
    while keep0 < total:
        k1 = min(k0 + int(chunk_tokens), int(n_tokens))
        keep1 = _pixels_for_tokens(k1)
        blocks.append((k0, k1, keep0, keep1))
        keep0 = keep1
        k0 = max(k1 - 2, k0 + 1)
    return blocks


# ================= 检测 =================
_yolo_model = None
_yolo_path = None
_YOLO_BATCH_DEFAULT = 16  # 检测批大小: 单批显存与视频总长无关 (list 输入会被 ultralytics 当成一个大批次)

# Element Tile Edit 转换脚本 (tools/convert_yolo_to_safetensors.py) 生成的 YOLO safetensors 格式标识
_YOLO_ST_FORMAT = "ets_yolo_safetensors_v1"


def _st_header(path):
    """仅读取 safetensors 头部：返回 (keys, metadata)；失败返回 (None, {})。"""
    try:
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return None, {}
            n = struct.unpack("<Q", raw)[0]
            if n <= 0 or n > 256 * 1024 * 1024:
                return None, {}
            hdr = json.loads(f.read(n))
    except Exception:
        return None, {}
    if not isinstance(hdr, dict):
        return None, {}
    meta = hdr.get("__metadata__")
    if not isinstance(meta, dict):
        meta = {}
    return set(hdr.keys()) - {"__metadata__"}, meta


def is_supported_yolo_safetensors(path):
    """True: 带 ets_yolo_safetensors_v1 元数据的 YOLO safetensors（可无 pickle 加载）。"""
    if not str(path).lower().endswith(".safetensors"):
        return False
    _keys, meta = _st_header(path)
    return bool(meta) and meta.get("format") == _YOLO_ST_FORMAT


def _load_yolo_safetensors(path):
    """无 pickle 加载 YOLO safetensors：按元数据里的网络 YAML 用当前 ultralytics 重建网络，再灌入张量权重。

    同时补回旧版 checkpoint 与新版 ultralytics 的结构差异（旧 YOLOv8 SPPF.cv1 的 SiLU、pose 的 kpt_shape），
    并按原 dtype（fp16/fp32）载入，检测结果与对应 .pt 一致。
    """
    import yaml
    from safetensors.torch import load_file
    from ultralytics import YOLO

    _keys, meta = _st_header(path)
    if not meta or meta.get("format") != _YOLO_ST_FORMAT:
        raise RuntimeError(
            f"[H3-FaceFix] not an Element Tile Edit YOLO safetensors file (missing '{_YOLO_ST_FORMAT}' metadata): "
            f"{os.path.basename(path)} — convert it with tools/convert_yolo_to_safetensors.py")
    try:
        cfg = json.loads(meta.get("yaml") or "{}")
    except Exception as e:
        raise RuntimeError(f"[H3-FaceFix] bad YOLO safetensors metadata (yaml): {e}")
    if not isinstance(cfg, dict) or not cfg:
        raise RuntimeError("[H3-FaceFix] YOLO safetensors metadata has no architecture yaml")
    cfg.pop("yaml_file", None)
    scale = str(cfg.get("scale") or meta.get("scale") or "n") or "n"
    # ultralytics 从 YAML 文件名里的 scale 字符（如 yolov8n 的 n）决定网络宽度/深度，临时文件名必须带上它
    tmp_dir = tempfile.mkdtemp(prefix="h3_yolo_")
    try:
        yp = os.path.join(tmp_dir, f"yolov8{scale}.yaml")
        with open(yp, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True)
        yolo = YOLO(yp)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    model = yolo.model
    sd = load_file(path)
    try:
        model.load_state_dict(sd, strict=True)
    except Exception as e:
        raise RuntimeError(f"[H3-FaceFix] YOLO safetensors weights do not match architecture: {e}")

    dt = str(meta.get("dtype") or "").lower().replace("torch.", "")
    try:
        if dt == "float16":
            model.half()
        elif dt == "bfloat16":
            model.bfloat16()
    except Exception:
        pass

    # 旧版 YOLOv8 的 SPPF.cv1 带 SiLU；新版 ultralytics 新建网络时是 Identity，不补回检测框会偏移
    if str(meta.get("sppf_act") or "").lower() == "silu":
        for mod in model.modules():
            if mod.__class__.__name__ == "SPPF" and hasattr(mod, "cv1"):
                mod.cv1.act = torch.nn.SiLU(inplace=True)

    if meta.get("kpt_shape"):
        try:
            model.kpt_shape = [int(v) for v in json.loads(meta["kpt_shape"])]
        except Exception:
            pass

    names = {}
    try:
        raw_names = json.loads(meta.get("names") or "{}")
        if isinstance(raw_names, dict):
            names = {int(k): str(v) for k, v in raw_names.items()}
    except Exception:
        names = {}
    if names:
        model.names = names
    task = str(meta.get("task") or getattr(model, "task", "detect") or "detect")
    model.task = task
    try:
        model.eval()
    except Exception:
        pass
    try:
        yolo.task = task
        if names:
            yolo.names = names
        ov = json.loads(meta.get("overrides") or "{}")
        if isinstance(ov, dict) and ov:
            yolo.overrides.update(ov)
    except Exception:
        pass
    return yolo


def load_yolo_model(model_path):
    """加载 YOLO 模型：.safetensors 走无 pickle 重建加载；.pt/.pth 等仍走 ultralytics.YOLO(path)。"""
    if str(model_path).lower().endswith(".safetensors"):
        return _load_yolo_safetensors(model_path)
    from ultralytics import YOLO
    return YOLO(model_path)


def detect_faces_yolo(frames_u8, conf=0.3, model_path="", batch_size=_YOLO_BATCH_DEFAULT):
    global _yolo_model, _yolo_path
    if not model_path:
        raise ValueError("face_model is empty: a YOLO face-weights path is required (e.g. face_yolov9c.pt / face_yolov9c.safetensors)"
                         "\nface_model 为空: 需要 YOLO 人脸权重路径 (如 face_yolov9c.pt / face_yolov9c.safetensors)")
    if _yolo_model is None or _yolo_path != model_path:
        _yolo_model = load_yolo_model(model_path)
        _yolo_path = model_path
    bs = max(1, int(batch_size))
    out = []
    pbar = comfy.utils.ProgressBar(len(frames_u8)) if _HAS_COMFY else None   
    for start in range(0, len(frames_u8), bs):
        _check_interrupt()
        bgr_frames = [np.ascontiguousarray(f[..., ::-1]) for f in frames_u8[start:start + bs]]
        results = _yolo_model.predict(source=bgr_frames, conf=conf, verbose=False)
        for r in results:
            boxes = []
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), s in zip(xyxy, confs):
                    boxes.append((float(x1), float(y1), float(x2), float(y2), float(s)))
            out.append(boxes)
        if pbar is not None:                                                  
            pbar.update(min(bs, len(frames_u8) - start))                      
    return out



def detect_faces(frames_u8, opt):
    conf = float(opt.get("conf", 0.3))
    model_path = (opt.get("model") or "").strip()
    batch_size = int(opt.get("batch_size", _YOLO_BATCH_DEFAULT))
    return detect_faces_yolo(frames_u8, conf, model_path, batch_size=batch_size)


# ================= 稳定轨迹 (旧单脸路径兼容保留) =================
def build_stable_track(per_frame, expand_f):
    T = len(per_frame)
    raw = [max(fr, key=lambda x: x[4])[:4] if fr else None for fr in per_frame]
    idx = [i for i, b in enumerate(raw) if b is not None]
    if not idx:
        return None
    filled = []
    for i in range(T):
        if raw[i] is not None:
            filled.append(list(raw[i]))
            continue
        prev = next((j for j in range(i - 1, -1, -1) if raw[j] is not None), None)
        nxt = next((j for j in range(i + 1, T) if raw[j] is not None), None)
        if prev is None:
            filled.append(list(raw[nxt]))
        elif nxt is None:
            filled.append(list(raw[prev]))
        else:
            r = (i - prev) / float(nxt - prev)
            filled.append([a + (b - a) * r for a, b in zip(raw[prev], raw[nxt])])
    sm = []
    for i in range(T):
        win = filled[max(0, i - 2): i + 3]
        sm.append([float(np.median([w[k] for w in win])) for k in range(4)])
    ws = sorted(b[2] - b[0] for b in sm)
    hs = sorted(b[3] - b[1] for b in sm)
    med = max(ws[len(ws) // 2], hs[len(hs) // 2])
    S = int(round(med * (1.0 + expand_f)))
    S = max(64, (min(S, 1024) // 16) * 16)
    return sm, S


# ================= 像素域缩放 + 编码 =================
def upscale_and_encode(vae, frames, out_h, out_w, want_t=None, tag=""):
    up = comfy.utils.common_upscale(frames.movedim(-1, 1).contiguous(), int(out_w), int(out_h),
                                    "lanczos", "disabled").movedim(1, -1)
    return encode_frames_adaptive(vae, up.contiguous(), want_t=want_t, tag=tag)


_VAE_LAYOUT_CACHE = {}   


def encode_frames_adaptive(vae, frames, want_t=None, tag=""):
    _names = ["BHWC5", "BCTHW", "BHWC4"]
    _key = None
    try:
        _key = (id(vae), type(vae).__name__)
    except Exception:
        _key = None
    _cached = _VAE_LAYOUT_CACHE.get(_key) if _key is not None else None
    if _cached is not None and _cached in _names:
        _names = [_cached] + [x for x in _names if x != _cached]

    def _cand(nm, f):
        if nm == "BHWC5":
            return f.unsqueeze(0)
        if nm == "BCTHW":
            return f.unsqueeze(0).permute(0, 4, 1, 2, 3)
        return f

    cands = [(nm, _cand(nm, frames)) for nm in _names]
    errs = []
    for t_, f in cands:
        try:
            lat = vae.encode(f)
            if lat.dim() == 4:
                lat = lat.unsqueeze(2)
            if lat.dim() == 5 and (want_t is None or int(lat.shape[2]) == want_t):
                if _key is not None and _VAE_LAYOUT_CACHE.get(_key) != t_:
                    if len(_VAE_LAYOUT_CACHE) > 16:   
                        _VAE_LAYOUT_CACHE.clear()
                    _VAE_LAYOUT_CACHE[_key] = t_
                vlog(f"[H3-Enc]{tag} layout={t_} → {tuple(lat.shape)} ok\n[H3-Enc]{tag} 布局={t_} → {tuple(lat.shape)} ok")
                return lat
            errs.append(f"{t_}→{tuple(lat.shape)}")
        except Exception as e:
            errs.append(f"{t_}→{type(e).__name__}: {e}")
    warn(f"[H3-Enc]{tag} all layouts failed (want_t={want_t}, input {tuple(frames.shape)}): {errs}\n"
         f"[H3-Enc]{tag} 全部布局失败 (want_t={want_t}, 输入{tuple(frames.shape)}): {errs}")
    return None


# ================= 羽化权重 =================
def _edge_weight(n, f, device, dtype):
    w = torch.ones(n, device=device, dtype=torch.float32)
    if f > 0 and n > 2 * f:
        r = torch.linspace(1.0 / (f + 1), 1.0, f, device=device)
        w[:f] = r
        w[-f:] = r.flip(0)
    return w.to(dtype)


def _rect_weight(h, w, f, device, dtype):
    return _edge_weight(h, f, device, dtype)[:, None] \
        * _edge_weight(w, f, device, dtype)[None, :]


# ============ SeC-4B 多人身份追踪 ============

_SEC_MODEL_CACHE = {}  


def list_sec_models():
    """扫描 models/sams 下的 SeC 单文件权重 (排除已废弃的 fp8)。"""
    out, seen = [], set()
    prefer = ["SeC-4B-fp16.safetensors", "SeC-4B-bf16.safetensors", "SeC-4B-fp32.safetensors"]
    try:
        sams_dirs = folder_paths.get_folder_paths("sams")
    except Exception:
        sams_dirs = [os.path.join(folder_paths.models_dir, "sams")]
    for d in sams_dirs:
        if not os.path.isdir(d):
            continue
        for fn in prefer + sorted(os.listdir(d)):
            if fn in seen or "fp8" in fn.lower():
                continue
            p = os.path.join(d, fn)
            if fn.endswith(".safetensors") and "sec" in fn.lower() and os.path.isfile(p):
                out.append(fn)
                seen.add(fn)
    return out


def _resolve_sec_model_path(model_file):
    try:
        sams_dirs = folder_paths.get_folder_paths("sams")
    except Exception:
        sams_dirs = [os.path.join(folder_paths.models_dir, "sams")]
    if model_file:
        for d in sams_dirs:
            p = os.path.join(d, model_file)
            if os.path.isfile(p):
                return p, model_file
        raise FileNotFoundError(f"[H3-FaceFix] SeC model not found: {model_file}\n"
                                f"[H3-FaceFix] 未找到 SeC 模型: {model_file}")
    models = list_sec_models()
    if not models:
        raise RuntimeError("[H3-FaceFix] no SeC-4B weights in ComfyUI/models/sams/ "
                           "(download SeC-4B-fp16.safetensors)\n"
                           "[H3-FaceFix] models/sams 下没有 SeC-4B 权重 (请下载 SeC-4B-fp16.safetensors)")
    for d in sams_dirs:
        p = os.path.join(d, models[0])
        if os.path.isfile(p):
            return p, models[0]
    raise FileNotFoundError("[H3-FaceFix] SeC weights missing")


def load_sec_model(model_file="", device="auto", use_flash_attn=True, allow_mask_overlap=True):
    """加载内置 SeC-4B (fp16/bf16/fp32, fp8 上游已废弃), 进程级缓存。
    加载流程与上游加载器一致: 空权重初始化 → safetensors 逐张量搬入 → eval →
    preparing_for_generation → fp16 数值稳定性 forward_pre_hook。"""
    from . import sec_engine
    SeCConfig, SeCModel = sec_engine.core()
    model_config_dir = sec_engine.config_dir()
    path, fname = _resolve_sec_model_path(model_file)
    precision = ("fp32" if "-fp32" in fname else "bf16" if "-bf16" in fname else "fp16")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif device.startswith("gpu"):
        device = f"cuda:{int(device[3:])}"
    dev = torch.device(device)
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map[precision]
    if dev.type == "cpu" and torch_dtype != torch.float32:
        vlog("[H3-FaceFix] CPU requires fp32, converting\n[H3-FaceFix] CPU 模式需 fp32, 已转换")
        torch_dtype = torch.float32
    if torch_dtype == torch.float32 and use_flash_attn:
        vlog("[H3-FaceFix] fp32 incompatible with flash-attn, disabled\n[H3-FaceFix] fp32 与 flash-attn 不兼容, 已关闭")
        use_flash_attn = False
    key = (path, str(dev), bool(use_flash_attn), bool(allow_mask_overlap))
    if key in _SEC_MODEL_CACHE:
        return _SEC_MODEL_CACHE[key]
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    config = SeCConfig.from_pretrained(model_config_dir)
    config.hydra_overrides_extra = [
        f"++model.non_overlap_masks={'false' if allow_mask_overlap else 'true'}"]
    try:
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        with init_empty_weights():
            model = SeCModel(config, use_flash_attn=use_flash_attn)
        state_dict = load_file(path)
        for name, param in state_dict.items():
            set_module_tensor_to_device(model, name, device="cpu", value=param)
        del state_dict
        model = model.eval()
    except ImportError:
        model = SeCModel(config, use_flash_attn=use_flash_attn)
        state_dict = load_file(path)
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        model = model.eval()
    model = model.to(device=dev, dtype=torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_config_dir, trust_remote_code=True)
    model.preparing_for_generation(tokenizer=tokenizer, torch_dtype=torch_dtype)
    if dev.type == "cuda" and torch_dtype != torch.float32:
        import torch.nn as nn
        int_dtypes = (torch.long, torch.int, torch.int32, torch.int64)

        def _dtype_hook(module, args, kwargs):
            pd = None
            for p_ in module.parameters():
                pd = p_.dtype
                break
            if pd is None or isinstance(module, nn.Embedding):
                return args, kwargs
            na = tuple(a if (not isinstance(a, torch.Tensor) or a.dtype in int_dtypes or a.dtype == pd)
                       else a.to(pd) for a in args)
            nk = {k: (v if (not isinstance(v, torch.Tensor) or v.dtype in int_dtypes or v.dtype == pd)
                      else v.to(pd)) for k, v in kwargs.items()}
            return na, nk

        for m in model.modules():
            if len(list(m.parameters(recurse=False))) > 0:
                m.register_forward_pre_hook(_dtype_hook, with_kwargs=True)
    _SEC_MODEL_CACHE[key] = model
    log(f"[H3-FaceFix] SeC-4B loaded (built-in engine): {fname} [{precision}] on {dev}\n"
        f"[H3-FaceFix] SeC-4B 已加载 (内置引擎): {fname} [{precision}] @ {dev}")
    return model


def unload_sec_model():
    """释放 SeC-4B 显存 (追踪完成后调用, 给 H3/VAE 让位)。"""
    for k, m in list(_SEC_MODEL_CACHE.items()):
        try:
            m.to("cpu")
        except Exception:
            pass
        del m
    _SEC_MODEL_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log("[H3-FaceFix] SeC-4B unloaded, VRAM freed\n[H3-FaceFix] SeC-4B 已卸载, 显存已释放")


def _bbox_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _overlap_ratio(a, b):
    """重叠率 = 交集面积 / 较小框面积。修正 IoU 对包含关系的失真:
    紧致脸框完全落在头框内时 IoU=(w1/w2)² 可能 <0.3 被误判。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    amin = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / amin if amin > 0 else 0.0


def _mask2d(mask_or_logits):
    """兼容 torch/numpy 的 [H,W] / [1,H,W] / [1,1,H,W] 形状, 阈值>0 → 2D uint8。"""
    m = mask_or_logits
    if hasattr(m, "detach"):
        m = m.detach().float().cpu().numpy()
    m = np.asarray(m)
    while m.ndim > 2:
        m = m[0]
    return (m > 0.0).astype(np.uint8)


def _mask_extract(out):
    """从 SeC/SAM2 返回的第三元素中提取 mask 张量 (tensor / tuple / list / dict 兼容)。"""
    if torch.is_tensor(out):
        return out
    if isinstance(out, dict):
        for k in ("video_res_masks", "pred_masks", "masks", "low_res_masks"):
            v = out.get(k)
            if torch.is_tensor(v):
                return v
        return None
    if isinstance(out, (tuple, list)):
        for v in out:
            if torch.is_tensor(v):
                return v


def _mask_to_box(mask):
    """任意掩码形状 → 2D → 紧致 bbox; 空 mask 返回 None。"""
    m = _mask2d(mask)
    if m.ndim != 2:
        m = m.reshape(-1, m.shape[-2], m.shape[-1])[0]
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

def sec_track_identities(model, frames_u8, per_frame, tracking_direction="bidirectional",
                         mllm_memory_size=12, offload_video_to_cpu=True,
                         iou_thr=0.3, max_ids=6, attempt_gap=16, max_runs=None, tag=""):
    """YOLO 多框检测结果 → SeC-4B 逐身份跨帧追踪。
    返回: [{"id", "anchor", "boxes": [F] bbox|None, "masks": [F] uint8[0/1] [H,W]|None}, ...]
    masks 供 H3FaceCut 裁窗口 mask、H3FaceBlend 做 mask 贴回。
    v20.4: ① 门控冲突仲裁升级为 mask 优先 (box 仅在对方 mask 缺失时回退);
           ② 覆盖缺口的检出先尝试"归属"给现有轨迹 (fill_into 重传播补 mask),
              归属不成 (真·第三人) 才新建身份 — 修复交叉换位时同一身份被切碎。"""
    from PIL import Image
    F = int(frames_u8.shape[0])
    det_counts = [len(b) for b in per_frame]
    if not any(det_counts):
        return []
    if max_runs is None:
        max_runs = max(4, int(max_ids) * 2)
    runs_left = [int(max_runs)]
    state = None
    tmpdir = tempfile.mkdtemp(prefix="h3_sec_")
    try:
        for i in range(F):
            _check_interrupt()
            Image.fromarray(frames_u8[i]).save(os.path.join(tmpdir, f"{i:07d}.jpg"))
        state = model.grounding_encoder.init_state(
            video_path=tmpdir, offload_video_to_cpu=bool(offload_video_to_cpu),
            offload_state_to_cpu=False)

        _pbar_box = {"bar": None, "total": 0, "n": 0}

        def _shared_pbar():
            if not _HAS_COMFY:
                return None
            if _pbar_box["bar"] is None:
                _pbar_box["total"] = max(1, n_planned * F)
                _pbar_box["bar"] = comfy.utils.ProgressBar(_pbar_box["total"])
            return _pbar_box["bar"]

        def _pbar_tick(bar):
            if bar is None:
                return
            if _pbar_box["n"] < _pbar_box["total"]:
                _pbar_box["n"] += 1
                bar.update(1)

        def _track_one(anchor, box, obj_id, occupied=None, fill_into=None, bail_frames=0):
            _check_interrupt()
            if runs_left[0] <= 0:
                warn(f"[H3-FaceFix]{tag} SeC run budget exhausted, skip anchor@{anchor}\n"
                     f"[H3-FaceFix]{tag} SeC 尝试次数已达上限, 跳过锚点@{anchor}")
                return None
            runs_left[0] -= 1
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            pbar = _shared_pbar()
            if fill_into is not None:
                boxes, masks = fill_into   
            else:
                boxes = [None] * F
                masks = [None] * F
            struct_logged = [False]

            def _prompt_at(frame_idx, bx):
                model.grounding_encoder.reset_state(state)
                bx1, by1, bx2, by2 = [float(v) for v in bx[:4]]
                r = model.grounding_encoder.add_new_points_or_box(
                    inference_state=state, frame_idx=int(frame_idx), obj_id=int(obj_id),
                    points=None, labels=None,
                    box=np.asarray([bx1, by1, bx2, by2], dtype=np.float32))
                raw = _mask_extract(r[2] if isinstance(r, (tuple, list)) else r)
                if raw is None or not torch.is_tensor(raw):
                    raise RuntimeError(f"prompt output has no mask tensor (got {type(r).__name__})\n"
                                       f"打点输出中未找到 mask 张量")
                init_np = _mask2d(raw)
                if init_np.max() == 0:
                    raise RuntimeError("empty anchor mask from box prompt\n锚点 box 产出空 mask")
                boxes[int(frame_idx)] = [int(bx1), int(by1), int(bx2), int(by2)]
                masks[int(frame_idx)] = init_np
                return init_np.copy()

            class _SeCBailout(Exception):
                pass

            def _run(reverse, init_mask, start_idx, bail_frames=0):
                _since = [0]
                for f_idx, _obj_ids, out in model.propagate_in_video(
                        state, start_frame_idx=int(start_idx), max_frame_num_to_track=None,
                        reverse=reverse, init_mask=init_mask,
                        mllm_memory_size=int(mllm_memory_size)):
                    _check_interrupt()
                    if not struct_logged[0]:
                        struct_logged[0] = True
                    if f_idx is None or int(f_idx) < 0 or int(f_idx) >= F:
                        continue
                    _claimed = False
                    if boxes[int(f_idx)] is None:
                        raw = _mask_extract(out)
                        if raw is not None:
                            m = _mask2d(raw)
                            if m.max() > 0:
                                nb = _mask_to_box(m)
                                if nb is not None:
                                    _conflict = False
                                    if occupied is not None:
                                        for cb, cm in occupied[int(f_idx)]:
                                            if cm is not None:
                                                _mb, _cb = m > 0, cm > 0
                                                _amin = min(int(_mb.sum()), int(_cb.sum()))
                                                if _amin > 0 and float(
                                                        np.logical_and(_mb, _cb).sum()) / _amin >= float(iou_thr):
                                                    _conflict = True
                                                    break
                                                continue
                                            if _overlap_ratio(nb, cb) >= float(iou_thr):
                                                _conflict = True
                                                break
                                    if not _conflict:
                                        boxes[int(f_idx)] = nb
                                        masks[int(f_idx)] = m
                                        _pbar_tick(pbar)
                                        _claimed = True
                    if _claimed:
                        _since[0] = 0
                    else:
                        _since[0] += 1
                        if int(bail_frames) > 0 and _since[0] >= int(bail_frames):
                            raise _SeCBailout()


            def _safe(direction_name, reverse, start_idx, init_mask, bail_frames=0):
                cur_init, cur_start = init_mask, int(start_idx)
                for attempt in range(3):
                    try:
                        _run(reverse, cur_init, cur_start, bail_frames=bail_frames)
                        return
                    
                    except _SeCBailout:
                        vlog(f"[H3-FaceFix]{tag} identity#{obj_id}: no claim for {bail_frames} frame(s), "
                             f"{direction_name} propagation terminated early\n"
                             f"[H3-FaceFix]{tag} 身份#{obj_id}: 连续 {bail_frames} 帧无认领, "
                             f"{direction_name} 传播提前终止")
                        return

                    
                    except Exception as e:
                        if _is_interrupt(e):
                            raise
                        import traceback
                        warn(f"[H3-FaceFix]{tag} SeC identity#{obj_id} anchor@{anchor} "
                             f"{direction_name} attempt{attempt + 1}: propagate error: {e}\n"
                             f"[H3-FaceFix]{tag} SeC 身份#{obj_id} 锚点@{anchor} "
                             f"{direction_name} 第{attempt + 1}次传播异常: {e}")
                        vlog(traceback.format_exc())
                        good = [f for f, b in enumerate(boxes) if b is not None]
                        if reverse:
                            seg = [f for f in good if f < cur_start] or good
                            anchor_f = min(seg) if seg else None
                            nxt = (anchor_f - 1) if anchor_f is not None else None
                        else:
                            seg = [f for f in good if f > cur_start] or good
                            anchor_f = max(seg) if seg else None
                            nxt = (anchor_f + 1) if anchor_f is not None else None
                        if anchor_f is None or nxt is None or nxt < 0 or nxt >= F or attempt == 2:
                            return
                        try:
                            cur_start = nxt
                            cur_init = _prompt_at(anchor_f, boxes[anchor_f])
                        except Exception as e2:
                            warn(f"[H3-FaceFix]{tag} resume prompt failed: {e2}\n"
                                 f"[H3-FaceFix]{tag} 续传打点失败: {e2}")
                            return

            try:
                init = _prompt_at(anchor, box)
            except Exception as e:
                warn(f"[H3-FaceFix]{tag} SeC identity#{obj_id} anchor@{anchor}: prompt failed: {e}\n"
                     f"[H3-FaceFix]{tag} SeC 身份#{obj_id} 锚点@{anchor}: 打点失败: {e}")
                return None
            if tracking_direction == "forward":
                _safe("forward", False, anchor, init)
            elif tracking_direction == "backward":
                _safe("backward", True, anchor, init)
            else:  # bidirectional
                _safe("forward", False, anchor, init, bail_frames=bail_frames)
                _safe("backward", True, anchor, _prompt_at(anchor, box), bail_frames=bail_frames)
            n_hit = sum(1 for b in boxes if b is not None)
            n_msk = sum(1 for m in masks if m is not None)
            vlog(f"[H3-FaceFix]{tag} SeC identity#{obj_id} anchor@{anchor}: {n_hit}/{F} frames, masks {n_msk}/{F}\n"
                 f"[H3-FaceFix]{tag} SeC 身份#{obj_id} 锚点@{anchor}: {n_hit}/{F} 帧, mask {n_msk}/{F}")
            return (boxes, masks) if n_hit >= 2 else None

        tracks = []

        def _yolo_dedup(fx):
            out, used = [], []
            for d in per_frame[fx]:
                if any(_bbox_iou(d[:4], u) > 0.5 for u in used):
                    continue
                used.append(d[:4])
                out.append(d)
            return out

        def _distinct_sec(fx):
            uniq = []
            for t in tracks:
                b = t["boxes"][fx]
                if b is None:
                    continue
                if not any(_overlap_ratio(b, u) >= float(iou_thr) for u in uniq):
                    uniq.append(b)
            return uniq

        def _frame_covered(fx):
            dets = _yolo_dedup(fx)
            return (not dets) or len(dets) <= len(_distinct_sec(fx))

        def _coverage_of(fx, det):
            c = 0.0
            for t in tracks:
                b = t["boxes"][fx]
                if b is not None:
                    c = max(c, _overlap_ratio(det[:4], b))
            return c

        def _occ_snapshot():
            return [[(t["boxes"][i], (t["masks"][i] if t["masks"] is not None else None))
                     for t in tracks if t["boxes"][i] is not None] for i in range(F)]

        def _try_attribute(fx, det):
            """缺口内检出归还给现有轨迹。v20.4b: ±60 帧内所有有效框都参与比对、
            取最大重叠率 (交叉段邻近框常是劣化框, 只看最近一帧会漏), 候选唯一
            或最高票显著领先才归属 (歧义宁不并)。"""
            cands = []
            for t in tracks:
                if t["boxes"][fx] is not None:
                    continue
                best_r, found = 0.0, False
                for d in range(1, 61):
                    for j in (fx - d, fx + d):
                        if 0 <= j < F and t["boxes"][j] is not None:
                            found = True
                            best_r = max(best_r, _overlap_ratio(det[:4], t["boxes"][j][:4]))
                    if found and d >= 12:
                        break
                if found and best_r >= float(iou_thr):
                    cands.append((best_r, t))
            if not cands:
                return None
            cands.sort(key=lambda x: -x[0])
            if len(cands) >= 2 and cands[1][0] > cands[0][0] * 0.7:
                return None
            return cands[0][1]


        anchor0 = max(range(F), key=lambda i: det_counts[i])
        seeds, used = [], []
        for b in per_frame[anchor0]:
            if any(_bbox_iou(b[:4], u) > 0.5 for u in used):
                continue
            used.append(b[:4])
            seeds.append((anchor0, b[:4]))
            if len(seeds) >= int(max_ids):
                break
        n_planned = min(len(seeds), int(max_ids))
        for anchor, box in seeds:
            if len(tracks) >= int(max_ids) or runs_left[0] <= 0:
                break
            res = _track_one(anchor, box, obj_id=len(tracks) + 1, occupied=_occ_snapshot())
            if res is None:
                continue
            tracks.append({"id": len(tracks), "anchor": int(anchor), "boxes": res[0], "masks": res[1]})

        BRIDGE = 3
        for _pass in range(3):
            created = 0
            attr_total = 0
            f = 0
            while f < F:
                _check_interrupt()
                if len(tracks) >= int(max_ids) or runs_left[0] <= 0:
                    break
                if _frame_covered(f):
                    f += 1
                    continue
                a = f
                miss = 0
                f += 1
                while f < F and miss <= BRIDGE:
                    miss = miss + 1 if _frame_covered(f) else 0
                    f += 1
                f -= miss
                gap = (a, f)
                if gap[1] - gap[0] < 3:
                    continue
                best = max(range(gap[0], gap[1]),
                           key=lambda i: len(_yolo_dedup(i)) - len(_distinct_sec(i)))
                quota = max(0, len(_yolo_dedup(best)) - len(_distinct_sec(best)))
                if quota <= 0:
                    continue
                picked, pboxes = [], []
                for d in sorted(_yolo_dedup(best), key=lambda d: _coverage_of(best, d)):
                    if any(_bbox_iou(d[:4], pb) > 0.5 for pb in pboxes):
                        continue
                    picked.append(d)
                    pboxes.append(d[:4])
                seeded = 0
                attributed = 0
                for d in picked:
                    if _coverage_of(best, d) >= float(iou_thr):
                        continue  
                    t_attr = _try_attribute(best, d)
                    if t_attr is not None:
                        if _track_one(best, d[:4], obj_id=int(t_attr["id"]) + 1,
                                      occupied=_occ_snapshot(),
                                      fill_into=(t_attr["boxes"], t_attr["masks"]), bail_frames=24) is not None:
                            attributed += 1
                        continue
                    
                    if seeded >= quota or len(tracks) >= int(max_ids) or runs_left[0] <= 0:
                        continue
                    res = _track_one(best, d[:4], obj_id=len(tracks) + 1, occupied=_occ_snapshot(), bail_frames=24)
                    if res is None:
                        continue
                    tracks.append({"id": len(tracks), "anchor": int(best), "boxes": res[0], "masks": res[1]})
                    seeded += 1
                created += seeded
                attr_total += attributed
                vlog(f"[H3-FaceFix]{tag} uncovered gap [{gap[0]},{gap[1]}) -> "
                     f"{attributed} frame(s) attributed to existing track(s), "
                     f"{seeded} new identity(ies) (yolo {len(_yolo_dedup(best))} vs "
                     f"sec {len(_distinct_sec(best))})\n"
                     f"[H3-FaceFix]{tag} 覆盖缺口 [{gap[0]},{gap[1]}) → "
                     f"{attributed} 帧归属现有轨迹, {seeded} 个新身份 "
                     f"(检出 {len(_yolo_dedup(best))} vs SeC {len(_distinct_sec(best))})")
                if (created == 0 and attr_total == 0) or len(tracks) >= int(max_ids) or runs_left[0] <= 0:
                    break
            if created == 0 and attr_total == 0:
                break  

        tracks = [t for t in tracks
                  if sum(1 for b in t["boxes"] if b is not None) >= 3]

        if tracks:
            n_cov = sum(1 for i in range(F) if any(t["boxes"][i] is not None for t in tracks))
            n_det_notrack = sum(1 for i in range(F) if per_frame[i] and not any(
                t["boxes"][i] is not None for t in tracks))
            log(f"[H3-FaceFix]{tag} coverage: {n_cov}/{F} frames covered "
                f"(YOLO dets on {sum(det_counts)} frames, "
                f"{n_det_notrack} det-frames without track)\n"
                f"[H3-FaceFix]{tag} 覆盖统计: SeC 覆盖 {n_cov}/{F} 帧 "
                f"(YOLO 检出 {sum(det_counts)} 帧, 其中 {n_det_notrack} 检出帧无轨迹)")
        else:
            log(f"[H3-FaceFix]{tag} SeC produced no identities\n"
                f"[H3-FaceFix]{tag} SeC 未产出任何身份")
        return tracks
    finally:
        if state is not None:
            try:
                model.grounding_encoder.reset_state(state)
            except Exception:
                pass
        shutil.rmtree(tmpdir, ignore_errors=True)
