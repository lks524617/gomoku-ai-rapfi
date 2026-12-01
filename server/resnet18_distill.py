# -*- coding: utf-8 -*-
"""
五子棋网络蒸馏服务 v2 — 参考 iamlinxuhan/GomokuAI_ResNet18/network.py

相对旧版（3 通道 ResNet18 + 全局池化策略头）的实质改进：
  1. AlphaZero 风格 4 通道输入 + SE 注意力残差塔，保留棋盘空间信息；
  2. 策略头用 1x1 卷积直接输出 15x15 logits，不再靠全局池化猜落点；
  3. 8 向对称数据增强（旋转 + 翻转），策略坐标同步变换；
  4. 有界经验回放，缓解小样本连续训练导致的灾难性遗忘；
  5. 余弦退火 + 热重启 + 预热，AdamW + 梯度裁剪，CUDA 下启用 AMP；
  6. 硬件自适应网络规模；Checkpoint 保存结构参数与优化器状态，支持断点续训。

HTTP 接口保持兼容：/api/status /api/train /api/infer /api/reset /api/quit
独立端口 18767，不干扰 Rapfi 桥接 18766。
"""
import os
import sys
import json
import time
import math
import random
import threading
import urllib.request
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.amp import autocast, GradScaler
except Exception:  # 老版本 torch 兜底
    autocast = None
    GradScaler = None

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

PORT = 18767
HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.abspath(os.path.expanduser(
    os.environ.get("RESNET_CKPT", os.path.join(HERE, "resnet18_distill.pt"))))
SIZE = 15
REPLAY_CAP = int(os.environ.get("RESNET_REPLAY", "12000") or 12000)
torch.set_num_threads(max(1, min(6, (os.cpu_count() or 4) // 2)))


# ---------------- 硬件自适应结构 ----------------
def auto_arch():
    """根据设备自动选择网络规模，可用环境变量覆盖。"""
    use_cuda = os.environ.get("RESNET_CUDA", "1") != "0"
    device = torch.device("cuda:0" if use_cuda and torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        try:
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            mem_gb = 4.0
        if mem_gb < 2:
            tier = (32, 5, 16, 16, 64)
        elif mem_gb < 4:
            tier = (64, 7, 16, 16, 64)
        elif mem_gb < 8:
            tier = (128, 7, 32, 32, 128)
        else:
            tier = (192, 10, 48, 48, 192)
    else:
        cores = os.cpu_count() or 4
        tier = (64, 7, 16, 16, 64) if cores >= 8 else (32, 5, 16, 16, 64)

    def env_int(name, default):
        try:
            return int(os.environ.get(name, "") or default)
        except Exception:
            return default

    arch = {
        "filters": env_int("RESNET_FILTERS", tier[0]),
        "blocks": env_int("RESNET_BLOCKS", tier[1]),
        "policy_channels": env_int("RESNET_POLICY_CH", tier[2]),
        "value_channels": env_int("RESNET_VALUE_CH", tier[3]),
        "value_hidden": env_int("RESNET_VALUE_HIDDEN", tier[4]),
        "se": os.environ.get("RESNET_SE", "1") != "0",
        "board": SIZE,
        "name": "alpha-se-v2",
    }
    arch["filters"] = max(16, min(256, arch["filters"]))
    arch["blocks"] = max(1, min(15, arch["blocks"]))
    return arch, device


ARCH, DEVICE = auto_arch()


# ---------------- 网络：SE 残差塔 + 空间策略头 ----------------
class SELayer(nn.Module):
    """通道注意力，几乎不增加计算量，但对棋型识别有明显帮助。"""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = torch.sigmoid(self.fc2(F.relu(self.fc1(y))))
        return x * y.view(b, c, 1, 1)


class ResidualBlock(nn.Module):
    def __init__(self, channels, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SELayer(channels) if use_se else None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        return F.relu(out + x)


class AlphaGomokuNet(nn.Module):
    """输入 (N,4,15,15) → 策略 logits (N,225) + 价值 (N,) ∈ [-1,1]。"""

    def __init__(self, arch=None):
        super().__init__()
        a = dict(arch or ARCH)
        self.arch = a
        self.board = int(a.get("board", SIZE))
        c = int(a.get("filters", 64))
        pc = int(a.get("policy_channels", 16))
        vc = int(a.get("value_channels", 16))
        vh = int(a.get("value_hidden", 64))
        use_se = bool(a.get("se", True))
        n = self.board * self.board

        self.conv_initial = nn.Conv2d(4, c, 3, 1, 1, bias=False)
        self.bn_initial = nn.BatchNorm2d(c)
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(c, use_se) for _ in range(int(a.get("blocks", 7)))])

        self.policy_conv = nn.Conv2d(c, pc, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(pc)
        self.policy_fc = nn.Linear(pc * n, n)

        self.value_conv = nn.Conv2d(c, vc, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(vc)
        self.value_fc1 = nn.Linear(vc * n, vh)
        self.value_fc2 = nn.Linear(vh, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        nn.init.normal_(self.policy_fc.weight, mean=0, std=0.001)
        nn.init.constant_(self.policy_fc.bias, 0)
        nn.init.constant_(self.value_fc2.weight, 0)
        nn.init.constant_(self.value_fc2.bias, 0)

    def forward(self, x):
        x = F.relu(self.bn_initial(self.conv_initial(x)))
        for blk in self.res_blocks:
            x = blk(x)
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = self.policy_fc(p.flatten(1))
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = F.relu(self.value_fc1(v.flatten(1)))
        v = torch.tanh(self.value_fc2(v)).squeeze(1)
        return p, v

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


def ResNet18(arch=None):
    """兼容旧调用名；实际返回 AlphaZero 风格网络。"""
    return AlphaGomokuNet(arch)


def migrate_legacy_state(legacy, model):
    """把旧版 3 通道全局池化模型的前几层权重迁移到新网络，其余头重新初始化。"""
    ns = model.state_dict()
    try:
        old = legacy.get("conv1.weight")
        if old is not None and ns["conv_initial.weight"].shape[1] >= old.shape[1]:
            ns["conv_initial.weight"][:, :old.shape[1]] = old
        for a, b in [("bn1.weight", "bn_initial.weight"),
                     ("bn1.bias", "bn_initial.bias"),
                     ("bn1.running_mean", "bn_initial.running_mean"),
                     ("bn1.running_var", "bn_initial.running_var")]:
            if a in legacy and ns[b].shape == legacy[a].shape:
                ns[b] = legacy[a].clone()
        for i, src in enumerate(["layer1.0", "layer1.1"]):
            if i >= len(model.res_blocks):
                break
            for suffix in ["conv1.weight", "bn1.weight", "bn1.bias",
                           "bn1.running_mean", "bn1.running_var",
                           "conv2.weight", "bn2.weight", "bn2.bias",
                           "bn2.running_mean", "bn2.running_var"]:
                sa, db = src + "." + suffix, "res_blocks.%d." % i + suffix
                if sa in legacy and db in ns and ns[db].shape == legacy[sa].shape:
                    ns[db] = legacy[sa].clone()
        model.load_state_dict(ns)
        return True
    except Exception:
        return False


# ---------------- 状态 ----------------
class State:
    def __init__(self):
        self.lock = threading.RLock()
        self.arch = dict(ARCH)
        self.device = DEVICE
        self.model = AlphaGomokuNet(self.arch).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.use_amp = self.device.type == "cuda" and autocast is not None and GradScaler is not None
        self.scaler = GradScaler() if self.use_amp else None
        self.step = 0
        self.epochs = 0
        self.samples_seen = 0
        self.last_loss = None
        self.last_acc = None
        self.last_top3 = None
        self.last_value_mae = None
        self.lr = 1e-3
        self.history = []
        self.buffer = deque(maxlen=REPLAY_CAP)
        # ---- v2.1 可调超参（训练器 UI 可实时改，不必重启服务） ----
        self.cfg = {
            "base_lr": 1e-3,          # 基础学习率（schedule_lr 会按 warmup/cosine 缩放）
            "weight_decay": 1e-4,
            "grad_clip": 5.0,
            "value_weight": 0.5,      # 价值损失权重 lp + vw*lv
            "smoothing": 0.02,        # 策略标签平滑
            "augment": True,          # 8 向对称增强开关
            "replay": REPLAY_CAP,     # 回放池容量
            "epochs": 2,              # 每次 /api/train 默认 epoch
            "batch": 32,              # 每次 /api/train 默认 batch
            "accum": 1,               # 梯度累积
        }
        self.load()

    def reset_model(self, arch=None, keep_buffer=False):
        if arch:
            merged = dict(self.arch)
            for k in ("filters", "blocks", "policy_channels", "value_channels", "value_hidden", "se", "board"):
                if k in arch:
                    merged[k] = arch[k]
            merged["filters"] = max(16, min(256, int(merged.get("filters", 64))))
            merged["blocks"] = max(1, min(15, int(merged.get("blocks", 7))))
            merged["se"] = bool(merged.get("se", True))
            self.arch = merged
            self.model = AlphaGomokuNet(self.arch).to(self.device)
        else:
            self.model = AlphaGomokuNet(self.arch).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["base_lr"],
                                     weight_decay=self.cfg["weight_decay"])
        self.scaler = GradScaler() if self.use_amp else None
        self.step = 0
        self.epochs = 0
        self.samples_seen = 0
        self.last_loss = self.last_acc = self.last_top3 = self.last_value_mae = None
        self.history = []
        if not keep_buffer:
            self.buffer.clear()

    def load(self):
        if not os.path.isfile(CKPT):
            return
        try:
            ck = torch.load(CKPT, map_location="cpu", weights_only=False)
            saved_arch = ck.get("arch")
            if saved_arch:
                self.arch = dict(saved_arch)
                self.model = AlphaGomokuNet(self.arch).to(self.device)
                self.model.load_state_dict(ck["model"])
                print("[resnet] loaded alpha-se checkpoint, step=%s" % ck.get("step", 0), flush=True)
            else:
                ok = migrate_legacy_state(ck.get("model", {}), self.model)
                print("[resnet] legacy checkpoint %s" % ("partially migrated" if ok else "ignored"),
                      flush=True)
            self.model = self.model.to(self.device)
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
            if ck.get("optimizer"):
                try:
                    self.opt.load_state_dict(ck["optimizer"])
                except Exception:
                    pass
            self.step = int(ck.get("step", 0))
            self.epochs = int(ck.get("epochs", 0))
            self.samples_seen = int(ck.get("samples_seen", 0))
            self.history = ck.get("history", [])[-80:]
            saved_cfg = ck.get("cfg")
            if isinstance(saved_cfg, dict):
                for k, v in saved_cfg.items():
                    if k in self.cfg:
                        self.cfg[k] = v
            self.last_loss = self.history[-1]["loss"] if self.history else None
            self.last_acc = self.history[-1].get("acc") if self.history else None
            self.last_top3 = self.history[-1].get("top3") if self.history else None
        except Exception as e:
            print("[resnet] checkpoint load failed:", e, flush=True)

    def save(self):
        os.makedirs(os.path.dirname(CKPT) or ".", exist_ok=True)
        tmp = CKPT + ".tmp"
        torch.save({
            "version": 2,
            "arch": dict(self.arch),
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "step": self.step,
            "epochs": self.epochs,
            "samples_seen": self.samples_seen,
            "history": self.history[-80:],
            "cfg": dict(self.cfg),
        }, tmp)
        os.replace(tmp, CKPT)

    def schedule_lr(self, base_lr):
        """预热 + 余弦退火 + 周期热重启。"""
        warmup = 100
        cycle = max(400, warmup * 6)
        if self.step < warmup:
            scale = (self.step + 1) / float(warmup)
        else:
            pos = (self.step - warmup) % cycle
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * pos / cycle))
        lr = max(base_lr * 0.05, base_lr * scale)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.lr = lr
        return lr


ST = State()


# ---------------- 数据与增强 ----------------
def encode_plane(flat, side):
    """4 通道：本方子 / 对方子 / 黑行棋 / 白行棋。"""
    b = np.asarray(flat, dtype=np.float32).reshape(SIZE, SIZE)
    own = 1 if side == 1 else 2
    opp = 2 if side == 1 else 1
    return np.stack([
        (b == own).astype(np.float32),
        (b == opp).astype(np.float32),
        np.full((SIZE, SIZE), 1.0 if side == 1 else 0.0, dtype=np.float32),
        np.full((SIZE, SIZE), 1.0 if side != 1 else 0.0, dtype=np.float32),
    ])


def legal_mask(flat):
    return np.asarray(flat, dtype=np.float32).reshape(-1) == 0


def prepare(samples):
    out = []
    for s in samples or []:
        try:
            flat = s.get("b") or s.get("board")
            side = int(s.get("s") or s.get("side") or 1)
            mv = int(s.get("m") if s.get("m") is not None else s.get("move"))
            wr = float(s.get("w") if s.get("w") is not None else s.get("wr", 0.5))
        except Exception:
            continue
        if not isinstance(flat, list) or len(flat) != SIZE * SIZE or not (0 <= mv < SIZE * SIZE):
            continue
        if flat[mv] != 0:
            continue
        out.append((encode_plane(flat, side), mv, max(0.0, min(1.0, wr)) * 2 - 1))
    return out


def transform_sample(state, mv, k):
    """8 向对称变换：k 低比特翻转，高 2 比特旋转次数；目标坐标同步变换。"""
    k = int(k) & 7
    s, x, y = state, mv % SIZE, mv // SIZE
    if k & 1:
        s = np.flip(s, axis=2)
        x = SIZE - 1 - x
    for _ in range(k // 2):
        s = np.rot90(s, 1, axes=(1, 2))
        x, y = y, SIZE - 1 - x
    return np.ascontiguousarray(s, dtype=np.float32), y * SIZE + x


def masked_ce(logits, target, boards, smoothing=0.02):
    occupied = boards[:, 0:2].sum(dim=1).reshape(boards.size(0), -1) > 0.5
    mask = ~occupied
    masked = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    logp = F.log_softmax(masked, dim=1)
    nll = -logp.gather(1, target.unsqueeze(1)).squeeze(1)
    if smoothing > 0:
        n_legal = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        # 只在合法点上求均值，避免被 mask 的 -inf 污染导致 loss=inf
        legal_logp = torch.where(mask, logp, torch.zeros_like(logp))
        uniform = legal_logp.sum(dim=1) / n_legal.squeeze(1)
        nll = (1 - smoothing) * nll - smoothing * uniform
    return nll.mean()


# ---------------- HTTP ----------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _write(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/api/status"):
            with ST.lock:
                return self._write({
                    "ok": True, "service": "resnet18-distill",
                    "arch": dict(ST.arch),
                    "arch_name": ST.arch.get("name"),
                    "device": str(ST.device),
                    "checkpoint": CKPT, "exists": os.path.isfile(CKPT),
                    "params": ST.model.count_parameters(),
                    "step": ST.step, "epochs": ST.epochs,
                    "samples_seen": ST.samples_seen,
                    "last_loss": ST.last_loss, "last_acc": ST.last_acc,
                    "last_top3": ST.last_top3, "last_value_mae": ST.last_value_mae,
                    "buffer_size": len(ST.buffer), "lr": ST.lr,
                    "cfg": dict(ST.cfg), "history": ST.history[-40:]
                })
        return self._write({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception as e:
            return self._write({"ok": False, "error": "bad json: %s" % e}, 400)
        if self.path.startswith("/api/train"):
            return self.train(body)
        if self.path.startswith("/api/infer"):
            return self.infer(body)
        if self.path.startswith("/api/reset"):
            with ST.lock:
                arch = body.get("arch") if isinstance(body.get("arch"), dict) else None
                keep_buffer = bool(body.get("keep_buffer", False))
                ST.reset_model(arch=arch, keep_buffer=keep_buffer)
                if not arch:
                    try:
                        if os.path.isfile(CKPT):
                            os.remove(CKPT)
                    except Exception:
                        pass
            return self._write({"ok": True, "reset": True, "arch": dict(ST.arch)})
        if self.path.startswith("/api/config"):
            return self.configure(body)
        if self.path.startswith("/api/quit"):
            self._write({"ok": True, "bye": True})
            def bye():
                time.sleep(0.3)
                os._exit(0)
            threading.Thread(target=bye, daemon=True).start()
            return
        return self._write({"ok": False, "error": "not found"}, 404)

    def configure(self, body):
        """v2.1：运行时调整超参与网络结构，无需重启服务。
        - cfg：base_lr/weight_decay/grad_clip/value_weight/smoothing/augment/replay/epochs/batch/accum
        - arch：filters/blocks/policy_channels/value_channels/value_hidden/se（改变结构会重建模型并清空权重，可用 reset_ckpt 决定是否删盘上权重）
        """
        notes = []
        with ST.lock:
            cfg = body.get("cfg")
            if isinstance(cfg, dict):
                for k in list(ST.cfg.keys()):
                    if k not in cfg:
                        continue
                    v = cfg[k]
                    try:
                        if k in ("base_lr", "weight_decay", "value_weight", "smoothing"):
                            v = float(v)
                        elif k in ("grad_clip", "replay", "epochs", "batch", "accum"):
                            v = int(v)
                        elif k == "augment":
                            v = bool(v)
                    except Exception:
                        continue
                    if k == "base_lr":
                        ST.cfg[k] = max(1e-5, min(1e-2, v))
                    elif k == "weight_decay":
                        ST.cfg[k] = max(0.0, min(1e-2, v))
                    elif k == "grad_clip":
                        ST.cfg[k] = max(0.5, min(20.0, v))
                    elif k == "value_weight":
                        ST.cfg[k] = max(0.0, min(2.0, v))
                    elif k == "smoothing":
                        ST.cfg[k] = max(0.0, min(0.2, v))
                    elif k == "replay":
                        cap = max(200, min(60000, v))
                        ST.cfg[k] = cap
                        ST.buffer = deque(list(ST.buffer)[-cap:], maxlen=cap)
                    elif k == "epochs":
                        ST.cfg[k] = max(1, min(20, v))
                    elif k == "batch":
                        ST.cfg[k] = max(4, min(128, v))
                    elif k == "accum":
                        ST.cfg[k] = max(1, min(8, v))
                    elif k == "augment":
                        ST.cfg[k] = v
                    notes.append(k)
            arch = body.get("arch")
            if isinstance(arch, dict):
                before = dict(ST.arch)
                ST.reset_model(arch=arch, keep_buffer=True)
                changed = any(ST.arch.get(k) != before.get(k)
                              for k in ("filters", "blocks", "policy_channels",
                                        "value_channels", "value_hidden", "se"))
                if changed and bool(body.get("reset_ckpt", True)):
                    try:
                        if os.path.isfile(CKPT):
                            os.remove(CKPT)
                    except Exception:
                        pass
                notes.append("arch" if changed else "arch(same)")
            # 让优化器立即用上新学习率/衰减
            for g in ST.opt.param_groups:
                g["weight_decay"] = ST.cfg["weight_decay"]
            ST.save()
        return self._write({"ok": True, "updated": notes, "cfg": dict(ST.cfg),
                            "arch": dict(ST.arch), "params": ST.model.count_parameters()})

    def train(self, body):
        fresh = prepare(body.get("samples"))
        if len(fresh) < 8:
            return self._write({"ok": False, "error": "need >=8 labeled samples"}, 400)
        epochs = max(1, min(20, int(body.get("epochs", ST.cfg["epochs"]) or ST.cfg["epochs"])))
        batch = max(4, min(128, int(body.get("batch_size", ST.cfg["batch"]) or ST.cfg["batch"])))
        base_lr = max(1e-5, min(1e-2, float(body.get("lr", ST.cfg["base_lr"]) or ST.cfg["base_lr"])))
        accum = max(1, min(8, int(body.get("accum", ST.cfg["accum"]) or ST.cfg["accum"])))

        with ST.lock:
            ST.buffer.extend(fresh)
            pool = list(ST.buffer)
            # 新样本优先，同时回放一部分旧样本，避免学新忘旧
            recent = fresh[:]
            old_n = min(len(pool), max(len(fresh), batch * epochs * 4))
            older = random.sample(pool, old_n) if old_n > 0 else []
            train_items = recent + older
            if len(train_items) < batch:
                train_items = (train_items * (batch // max(1, len(train_items)) + 1))[:batch]

            nval = max(2, min(len(fresh) // 5, 64))
            va = fresh[:nval]

            ST.model.train()
            loss_sum = 0.0
            correct = 0
            top3_correct = 0
            seen = 0
            rec = {}
            aug_cursor = ST.step

            for ep in range(epochs):
                perm = list(range(len(train_items)))
                random.shuffle(perm)
                for i in range(0, len(perm), batch):
                    sel = [train_items[j] for j in perm[i:i + batch]]
                    states, moves, values = [], [], []
                    do_aug = bool(ST.cfg.get("augment", True))
                    for k, item in enumerate(sel):
                        ak = ((aug_cursor + k) & 7) if do_aug else 0
                        s, mv = transform_sample(item[0], item[1], ak)
                        states.append(s)
                        moves.append(mv)
                        values.append(item[2])
                    xb = torch.from_numpy(np.stack(states)).to(ST.device)
                    mb = torch.tensor(moves, dtype=torch.long, device=ST.device)
                    vb = torch.tensor(values, dtype=torch.float32, device=ST.device)

                    lr = ST.schedule_lr(base_lr)
                    ST.opt.zero_grad(set_to_none=True)
                    micro = max(1, len(sel) // accum)
                    for m in range(accum):
                        a, b = m * micro, min((m + 1) * micro, len(sel))
                        if a >= b:
                            break
                        xs, ms, vs = xb[a:b], mb[a:b], vb[a:b]
                        vw = ST.cfg.get("value_weight", 0.5)
                        sm = ST.cfg.get("smoothing", 0.02)
                        if ST.use_amp:
                            with autocast("cuda"):
                                pol, val = ST.model(xs)
                                lp = masked_ce(pol, ms, xs, smoothing=sm)
                                lv = F.mse_loss(val, vs)
                                loss = (lp + vw * lv) / accum
                            ST.scaler.scale(loss).backward()
                        else:
                            pol, val = ST.model(xs)
                            lp = masked_ce(pol, ms, xs, smoothing=sm)
                            lv = F.mse_loss(val, vs)
                            loss = (lp + vw * lv) / accum
                            loss.backward()
                        loss_sum += float((lp + vw * lv).item()) * (b - a)
                        seen += (b - a)

                    if ST.use_amp:
                        ST.scaler.unscale_(ST.opt)
                    torch.nn.utils.clip_grad_norm_(ST.model.parameters(), ST.cfg.get("grad_clip", 5.0))
                    if ST.use_amp:
                        ST.scaler.step(ST.opt)
                        ST.scaler.update()
                    else:
                        ST.opt.step()
                    ST.step += 1
                    aug_cursor += 1

            ST.model.eval()
            with torch.no_grad():
                if va:
                    xv = torch.from_numpy(np.stack([x[0] for x in va])).to(ST.device)
                    mv = torch.tensor([x[1] for x in va], dtype=torch.long, device=ST.device)
                    vv = torch.tensor([x[2] for x in va], dtype=torch.float32, device=ST.device)
                    if ST.use_amp:
                        with autocast("cuda"):
                            pol, val = ST.model(xv)
                    else:
                        pol, val = ST.model(xv)
                    occ = xv[:, 0:2].sum(dim=1).reshape(xv.size(0), -1) > 0.5
                    legal = pol.masked_fill(occ, torch.finfo(pol.dtype).min)
                    pred = legal.argmax(1)
                    top3 = legal.topk(3, dim=1).indices
                    correct = int((pred == mv).sum().item())
                    top3_correct = int((top3 == mv.unsqueeze(1)).any(1).sum().item())
                    value_mae = float((val - vv).abs().mean().item())
                    acc = correct / max(1, len(va))
                    t3 = top3_correct / max(1, len(va))
                else:
                    acc = t3 = value_mae = 0.0

            rec = {
                "epoch": ST.epochs + epochs,
                "loss": round(loss_sum / max(1, seen), 5),
                "acc": round(acc, 4),
                "top3": round(t3, 4),
                "value_mae": round(value_mae, 4),
                "lr": round(lr, 6),
                "n": len(fresh), "step": ST.step,
                "params": ST.model.count_parameters(),
            }
            ST.epochs += epochs
            ST.samples_seen += len(fresh)
            ST.last_loss = rec["loss"]
            ST.last_acc = rec["acc"]
            ST.last_top3 = rec["top3"]
            ST.last_value_mae = rec["value_mae"]
            ST.history.append(rec)
            ST.save()
        return self._write({"ok": True, "result": rec, "history": ST.history[-20:],
                            "samples": len(fresh), "params": ST.model.count_parameters(),
                            "arch": dict(ST.arch), "buffer_size": len(ST.buffer)})

    def infer(self, body):
        flat = body.get("board")
        side = int(body.get("side", 1) or 1)
        top_n = max(1, min(10, int(body.get("top_n", 5) or 5)))
        if not isinstance(flat, list) or len(flat) != SIZE * SIZE:
            return self._write({"ok": False, "error": "bad board"}, 400)
        with ST.lock:
            ST.model.eval()
            with torch.no_grad():
                x = torch.from_numpy(encode_plane(flat, side)).unsqueeze(0).to(ST.device)
                if ST.use_amp:
                    with autocast("cuda"):
                        pol, val = ST.model(x)
                else:
                    pol, val = ST.model(x)
                probs = F.softmax(pol[0].float(), dim=0).cpu().numpy()
                for i in range(SIZE * SIZE):
                    if flat[i] != 0:
                        probs[i] = 0
                order = np.argsort(-probs)[:top_n]
                top = [{"i": int(i), "x": int(i % SIZE), "y": int(i // SIZE),
                        "p": round(float(probs[i]), 4)} for i in order]
                return self._write({"ok": True, "value": round(float(val.item()), 4),
                                    "winrate": round((float(val.item()) + 1) / 2, 4),
                                    "top": top, "step": ST.step,
                                    "arch": dict(ST.arch)})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    try:
        urllib.request.urlopen("http://127.0.0.1:%d/api/status" % PORT, timeout=1).read()
        print("[resnet] already running on port %d; exit" % PORT, flush=True)
        return
    except Exception:
        pass
    print("[resnet] Gomoku network service on http://127.0.0.1:%d" % PORT, flush=True)
    print("[resnet] device=%s arch=%s" % (DEVICE, ARCH), flush=True)
    print("[resnet] checkpoint:", CKPT, "params:", ST.model.count_parameters(), flush=True)
    for _ in range(40):
        try:
            Server(("127.0.0.1", PORT), Handler).serve_forever()
            break
        except OSError:
            time.sleep(0.25)
    print("[resnet] service stopped", flush=True)


if __name__ == "__main__":
    main()
