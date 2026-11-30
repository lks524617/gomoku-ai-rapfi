# -*- coding: utf-8 -*-
"""
ResNet18 权重蒸馏服务：用 Rapfi 标注样本（策略走点 + 价值胜率）训练真实 ResNet18。
独立端口 18767，不干扰原 Rapfi 桥接 18766。仅依赖 torch / numpy / 标准库。
"""
import os, sys, json, time, threading, math, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

PORT = 18767
HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.abspath(os.path.expanduser(
    os.environ.get("RESNET_CKPT", os.path.join(HERE, "resnet18_distill.pt"))))
SIZE = 15
torch.set_num_threads(max(1, min(6, (os.cpu_count() or 4) // 2)))

# ---------------- 真实 ResNet18（BasicBlock 2/2/2/2，64/128/256/512） ----------------
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes))
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make(64, 64, 2, 1)
        self.layer2 = self._make(64, 128, 2, 2)
        self.layer3 = self._make(128, 256, 2, 2)
        self.layer4 = self._make(256, 512, 2, 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc_policy = nn.Linear(512, SIZE * SIZE)
        self.fc_value = nn.Linear(512, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    @staticmethod
    def _make(inplanes, planes, blocks, stride):
        layers = [BasicBlock(inplanes, planes, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes, 1))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.fc_policy(x), torch.tanh(self.fc_value(x)).squeeze(1)

# ---------------- 状态 ----------------
class State:
    def __init__(self):
        self.lock = threading.RLock()
        self.model = ResNet18()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.step = 0
        self.epochs = 0
        self.samples_seen = 0
        self.last_loss = None
        self.last_acc = None
        self.history = []
        self.load()
    def load(self):
        if os.path.isfile(CKPT):
            try:
                ck = torch.load(CKPT, map_location="cpu", weights_only=False)
                self.model.load_state_dict(ck["model"])
                self.step = int(ck.get("step", 0))
                self.epochs = int(ck.get("epochs", 0))
                self.samples_seen = int(ck.get("samples_seen", 0))
                self.history = ck.get("history", [])[-80:]
                self.last_loss = self.history[-1]["loss"] if self.history else None
                self.last_acc = self.history[-1].get("acc") if self.history else None
            except Exception as e:
                print("[resnet] checkpoint load failed:", e, flush=True)
    def save(self):
        os.makedirs(os.path.dirname(CKPT) or ".", exist_ok=True)
        torch.save({"model": self.model.state_dict(), "step": self.step,
                    "epochs": self.epochs, "samples_seen": self.samples_seen,
                    "history": self.history[-80:]}, CKPT)

ST = State()

# ---------------- 数据 ----------------
def encode_plane(flat, side):
    b = np.asarray(flat, dtype=np.float32).reshape(15, 15)
    own = 1.0 if side == 1 else 2.0
    opp = 2.0 if side == 1 else 1.0
    return np.stack([(b == own).astype(np.float32),
                     (b == opp).astype(np.float32),
                     np.full((15, 15), 1.0 if side == 1 else 0.0, dtype=np.float32)])

def legal_mask(flat):
    return np.asarray(flat, dtype=np.float32).reshape(-1) == 0

def prepare(samples):
    X, YM, YV = [], [], []
    for s in samples:
        try:
            flat = s.get("b") or s.get("board")
            side = int(s.get("s") or s.get("side") or 1)
            mv = int(s.get("m") if s.get("m") is not None else s.get("move"))
            wr = float(s.get("w") if s.get("w") is not None else s.get("wr", 0.5))
        except Exception:
            continue
        if not isinstance(flat, list) or len(flat) != 225 or not (0 <= mv < 225):
            continue
        if flat[mv] != 0:
            continue
        X.append(encode_plane(flat, side))
        YM.append(mv)
        YV.append(max(0.0, min(1.0, wr)) * 2 - 1)  # value 用 tanh 输出，目标映射到 [-1,1]
    if not X:
        return None
    return (torch.from_numpy(np.stack(X)),
            torch.tensor(YM, dtype=torch.long),
            torch.tensor(YV, dtype=torch.float32))

def masked_ce(logits, target, boards):
    # 只用棋子平面判断占位；第三平面是行棋方标记，不能参与占用判断
    occupied = boards[:, 0:2].sum(dim=1).reshape(boards.size(0), -1) > 0.5
    mask = ~occupied
    neg = torch.tensor(-1e6, dtype=logits.dtype)
    masked = torch.where(mask, logits, neg)
    return F.cross_entropy(masked, target)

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
                return self._write({"ok": True, "service": "resnet18-distill",
                    "checkpoint": CKPT, "exists": os.path.isfile(CKPT),
                    "params": sum(p.numel() for p in ST.model.parameters()),
                    "step": ST.step, "epochs": ST.epochs,
                    "samples_seen": ST.samples_seen,
                    "last_loss": ST.last_loss, "last_acc": ST.last_acc,
                    "history": ST.history[-20:]})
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
                ST.model = ResNet18()
                ST.opt = torch.optim.Adam(ST.model.parameters(), lr=1e-3, weight_decay=1e-4)
                ST.step = ST.epochs = ST.samples_seen = 0
                ST.last_loss = ST.last_acc = None
                ST.history = []
                try:
                    if os.path.isfile(CKPT): os.remove(CKPT)
                except Exception:
                    pass
            return self._write({"ok": True, "reset": True})
        if self.path.startswith("/api/quit"):
            self._write({"ok": True, "bye": True})
            def bye():
                time.sleep(0.3)
                os._exit(0)
            threading.Thread(target=bye, daemon=True).start()
            return
        return self._write({"ok": False, "error": "not found"}, 404)
    def train(self, body):
        samples = body.get("samples")
        if not isinstance(samples, list) or len(samples) < 8:
            return self._write({"ok": False, "error": "need >=8 labeled samples"}, 400)
        epochs = max(1, min(20, int(body.get("epochs", 2) or 2)))
        batch = max(4, min(64, int(body.get("batch_size", 32) or 32)))
        lr = max(1e-5, min(1e-2, float(body.get("lr", 1e-3) or 1e-3)))
        data = prepare(samples)
        if data is None:
            return self._write({"ok": False, "error": "no valid samples"}, 400)
        X, YM, YV = data
        n = X.size(0)
        # 留出 20% 做验证（至少 2 条）
        nval = max(2, min(n // 5, 64))
        idx = torch.randperm(n)
        tr, va = idx[nval:], idx[:nval]
        if tr.numel() == 0:
            tr, va = idx, idx[:1]
        with ST.lock:
            for g in ST.opt.param_groups:
                g["lr"] = lr
            ST.model.train()
            hist = []
            for ep in range(epochs):
                perm = tr[torch.randperm(tr.numel())]
                total, correct, cnt = 0.0, 0, 0
                for i in range(0, perm.numel(), batch):
                    sel = perm[i:i + batch]
                    xb, mb, vb = X[sel], YM[sel], YV[sel]
                    ST.opt.zero_grad(set_to_none=True)
                    pol, val = ST.model(xb)
                    loss_p = masked_ce(pol, mb, xb)
                    loss_v = F.mse_loss(val, vb)
                    loss = loss_p + 0.5 * loss_v
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ST.model.parameters(), 5.0)
                    ST.opt.step()
                    total += float(loss.item()) * sel.numel()
                    correct += int((pol.argmax(1) == mb).sum().item())
                    cnt += sel.numel()
                    ST.step += 1
            ST.model.eval()
            with torch.no_grad():
                pol, _ = ST.model(X[va])
                mask = ~(X[va][:, 0:2].sum(dim=1).reshape(X[va].size(0), -1) > 0.5)
                pred = torch.where(mask, pol, torch.tensor(-1e6))
                acc = float((pred.argmax(1) == YM[va]).float().mean().item())
            rec = {"epoch": ST.epochs + epochs, "loss": round(total / max(1, cnt), 5),
                   "train_acc": round(correct / max(1, cnt), 4), "acc": round(acc, 4),
                   "n": n, "step": ST.step}
            ST.epochs += epochs
            ST.samples_seen += n
            ST.last_loss = rec["loss"]
            ST.last_acc = rec["acc"]
            ST.history.append(rec)
            ST.save()
        return self._write({"ok": True, "result": rec, "history": ST.history[-20:],
                            "samples": n, "params": sum(p.numel() for p in ST.model.parameters())})
    def infer(self, body):
        flat = body.get("board")
        side = int(body.get("side", 1) or 1)
        top_n = max(1, min(10, int(body.get("top_n", 5) or 5)))
        if not isinstance(flat, list) or len(flat) != 225:
            return self._write({"ok": False, "error": "bad board"}, 400)
        with ST.lock:
            ST.model.eval()
            with torch.no_grad():
                x = torch.from_numpy(encode_plane(flat, side)).unsqueeze(0)
                pol, val = ST.model(x)
                probs = F.softmax(pol[0], dim=0).cpu().numpy()
                for i in range(225):
                    if flat[i] != 0:
                        probs[i] = 0
                order = np.argsort(-probs)[:top_n]
                top = [{"i": int(i), "x": int(i % 15), "y": int(i // 15),
                        "p": round(float(probs[i]), 4)} for i in order]
                return self._write({"ok": True, "value": round(float(val.item()), 4),
                                    "winrate": round((float(val.item()) + 1) / 2, 4),
                                    "top": top, "step": ST.step})

class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

def main():
    # 启动脚本可能重复触发：已有服务在跑就直接退出，避免端口冲突。
    try:
        urllib.request.urlopen("http://127.0.0.1:%d/api/status" % PORT, timeout=1).read()
        print("[resnet] already running on port %d; exit" % PORT, flush=True)
        return
    except Exception:
        pass
    print("[resnet] ResNet18 distill service on http://127.0.0.1:%d" % PORT, flush=True)
    print("[resnet] checkpoint:", CKPT, "params:",
          sum(p.numel() for p in ST.model.parameters()), flush=True)
    for _ in range(40):
        try:
            Server(("127.0.0.1", PORT), Handler).serve_forever()
            break
        except OSError:
            time.sleep(0.25)  # 端口尚未完全释放时短暂等待
    print("[resnet] service stopped", flush=True)

if __name__ == "__main__":
    main()
