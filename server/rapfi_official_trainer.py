# -*- coding: utf-8 -*-
"""
Rapfi 官方训练器本地服务。

链路：Rapfi 原生引擎自对弈采样 -> simple_binary 数据集 -> 官方 pytorch-nnue-trainer
train.py 训练 -> export.py 导出 bin-lz4 权重（Rapfi 引擎直接可读）。

端口 18768，独立于 Rapfi 桥接 18766 和 ResNet18 服务 18767。
"""
import ctypes
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 18768
PY = sys.executable
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent

# 数据、运行目录和权重的根目录。默认放在用户数据目录，可用环境变量覆盖。
default_root = (Path(os.environ["LOCALAPPDATA"]) / "GomokuAI"
                if os.name == "nt" and os.environ.get("LOCALAPPDATA")
                else Path.home() / ".local" / "share" / "gomoku-ai")
ROOT = Path(os.environ.get("GOMOKU_DATA_DIR", str(default_root))).expanduser()
REPO = ROOT / "rapfi-trainer"
DATA = ROOT / "rapfi-data"
RUNS = ROOT / "rapfi-runs"
WEIGHTS = ROOT / "rapfi-weights"
LOG_FILE = ROOT / "rapfi_trainer_service.log"
BRIDGE = os.environ.get("RAPFI_BRIDGE_URL", "http://127.0.0.1:18766")

# 官方 pytorch-nnue-trainer 源码。优先仓库内 third_party 副本，可用环境变量指定。
_upstream_env = os.environ.get("RAPFI_TRAINER_DIR", "").strip()
if _upstream_env:
    UPSTREAM = Path(_upstream_env).expanduser().resolve()
else:
    UPSTREAM = PROJECT_ROOT / "third_party" / "pytorch-nnue-trainer"
    if not UPSTREAM.is_dir():
        UPSTREAM = ROOT / "rapfi-upstream" / "pytorch-nnue-trainer"

OPENINGS = [112, 111, 113, 97, 127, 96, 128, 52, 98, 126]
GEN = {"running": False, "total": 0, "games": 0, "positions": 0, "error": None}
TRAIN = {"running": False, "proc": None, "iter": 0, "total": 0, "rundir": "",
         "log": "", "error": None, "exitcode": None}
EXPORT = {"running": False, "output": "", "error": None}

for folder in (DATA, RUNS, WEIGHTS):
    folder.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def ensure_repo():
    ready = (REPO / "train.py").is_file() and (REPO / "export.py").is_file()
    if not ready:
        if not UPSTREAM.is_dir():
            return False
        REPO.mkdir(parents=True, exist_ok=True)
        for item in UPSTREAM.iterdir():
            if item.name in (".git", "run_dirs", "data", "__pycache__"):
                continue
            dst = REPO / item.name
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dst)
        ready = (REPO / "train.py").is_file() and (REPO / "export.py").is_file()
    if ready and os.name == "nt":
        # PyKeOps 在 Windows 上无条件 import fcntl；随仓库提供空实现 shim。
        shim = HERE / "fcntl.py"
        if shim.is_file():
            shutil.copy2(shim, REPO / "fcntl.py")
    return ready


def post_json(url, obj, timeout=30):
    data = json.dumps(obj).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def is_win(flat, last, side):
    x, y = last % 15, last // 15
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n = 1
        for sign in (1, -1):
            for k in range(1, 5):
                px, py = x + dx * k * sign, y + dy * k * sign
                if not (0 <= px < 15 and 0 <= py < 15) or flat[py * 15 + px] != side:
                    break
                n += 1
        if n >= 5:
            return True
    return False


def encode_entry(result, ply, move, positions):
    """simple_binary EntryHead: result(2) ply(9) boardsize(5) | rule(3) move(13).

    坐标编码为 (x << 5) | y，x/y 均为 0..14；move 与 position 都必须用同一编码。
    """
    code = ((move % 15) << 5) | (move // 15)
    head = struct.pack("<HH", result | (ply << 2) | (15 << 11), 0 | (code << 3))
    body = b""
    if ply:
        body = struct.pack("<%dH" % ply, *[((m % 15) << 5) | (m // 15) for m in positions])
    return head + body


def write_bin(path, entries):
    with open(path, "wb") as f:
        for result, ply, move, positions in entries:
            f.write(encode_entry(result, ply, move, positions))
    return path


def generate_data(opt):
    games = max(1, min(64, int(opt.get("games", 8))))
    plies = max(2, min(40, int(opt.get("plies", 12))))
    ms = max(80, min(2000, int(opt.get("time_ms", 200))))
    GEN.update(running=True, total=games, games=0, positions=0, error=None)
    log("Rapfi 采样开始：%d 局 x %d 手，每手 %dms" % (games, plies, ms))
    all_entries = []
    try:
        for g in range(games):
            board = [0] * 225
            first = OPENINGS[g % len(OPENINGS)]
            board[first] = 1
            moves = [first]
            cur = 2
            game_entries = []
            wr = 0.5
            last_side = 1
            for _ in range(plies):
                nested = [board[y * 15:(y + 1) * 15] for y in range(15)]
                res = post_json(BRIDGE + "/api/search",
                                {"board": nested, "side": cur, "time_ms": ms, "top_n": 1},
                                timeout=max(20, ms / 500 + 10))
                if not res.get("ok") or not res.get("move"):
                    raise RuntimeError("Rapfi 无有效着法: %s" % str(res.get("error", ""))[:120])
                x, y = int(res["move"][0]), int(res["move"][1])
                mv = y * 15 + x
                if not (0 <= mv < 225) or board[mv]:
                    break
                wr = float(res.get("winrate", 0.5))
                last_side = cur
                game_entries.append((0, len(moves), mv, moves[:]))
                board[mv] = cur
                moves.append(mv)
                if is_win(board, mv, cur):
                    break
                cur = 3 - cur
            # 终局结果：真实五连按赢家，未分胜负用最后一方引擎胜率折算
            if len(moves) > 1 and is_win(board, moves[-1], last_side):
                result = 2 if last_side == 1 else 0
            else:
                result = 1 if abs(wr - 0.5) < 0.05 else (2 if (wr > 0.5) == (last_side == 1) else 0)
            for entry in game_entries:
                all_entries.append((result,) + entry[1:])
            GEN["games"] = g + 1
            GEN["positions"] = len(all_entries)
        if len(all_entries) < 8:
            raise RuntimeError("有效样本不足 8 条")
        random_split = int(len(all_entries) * 0.9)
        train_entries = all_entries[:random_split]
        val_entries = all_entries[random_split:]
        for folder in (DATA / "train", DATA / "val"):
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("*.bin"):
                old.unlink()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        write_bin(DATA / "train" / ("selfplay_%s.bin" % stamp), train_entries)
        if val_entries:
            write_bin(DATA / "val" / ("val_%s.bin" % stamp), val_entries)
        log("Rapfi 采样完成：%d 条训练 / %d 条验证" % (len(train_entries), len(val_entries)))
    except Exception as e:
        GEN["error"] = str(e)
        log("Rapfi 采样失败：%s" % e)
    finally:
        GEN["running"] = False


def latest_ckpt(rundir):
    ckpts = sorted((Path(rundir) / "ckpts").glob("ckpt_*.pt"))
    return str(ckpts[-1]) if ckpts else None


def read_progress(rundir):
    path = Path(rundir) / "training_log.jsonl"
    if not path.is_file():
        return {}
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").strip().split("\n")
        last = json.loads(lines[-1])
        out = {"iter": int(last.get("it", 0))}
        loss = last.get("train_loss") or {}
        if isinstance(loss, dict):
            for key in ("policy", "value", "total"):
                if key in loss:
                    out[key] = loss[key]
        stat = last.get("running_stat") or {}
        if "it/s" in stat:
            out["it_s"] = stat["it/s"]
        return out
    except Exception:
        return {}


def run_train(opt):
    if not ensure_repo():
        TRAIN.update(error="未找到 pytorch-nnue-trainer", running=False)
        return
    iterations = max(10, min(2000000, int(opt.get("iterations", 200))))
    batch_size = max(8, min(1024, int(opt.get("batch_size", 128))))
    lr = float(opt.get("learning_rate", 0.001))
    model_type = str(opt.get("model_type", "mix6"))
    model_args = str(opt.get("model_args", "{dim_middle: 128, dim_policy: 16, dim_value: 32, input_type: basic-nostm}"))
    rundir = RUNS / ("run_%s" % time.strftime("%Y%m%d-%H%M%S"))
    rundir.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(REPO / "train.py"),
           "-r", str(rundir),
           "-d", str(DATA / "train"),
           "--dataset_type", "simple_binary",
           "--dataset_args", "{apply_symmetry: true, boardsizes: 15, fixed_board_size: 15, rules: [freestyle]}",
           "--model_type", model_type,
           "--model_args", model_args,
           "--batch_size", str(batch_size),
           "--iterations", str(iterations),
           "--save_interval", str(max(10, iterations // 4)),
           "--log_interval", str(max(1, iterations // 20)),
           "--val_interval", str(max(10, iterations // 4)),
           "--learning_rate", str(lr),
           "--weight_decay", "1e-7",
           "--clip_grad_norm", "1.0",
           "--loss_type", "KL+KL",
           "--num_worker", "0",
           "--use_cpu"]
    val_files = list((DATA / "val").glob("*.bin"))
    if val_files:
        cmd += ["-v", str(DATA / "val")]
    train_files = list((DATA / "train").glob("*.bin"))
    if not train_files:
        TRAIN.update(error="没有训练数据，请先采样", running=False)
        return
    TRAIN.update(running=True, proc=None, iter=0, total=iterations, rundir=str(rundir),
                 log=str(rundir / "stdout.log"), error=None, exitcode=None)
    log("官方训练启动：%s · %d iterations · batch %d" % (model_type, iterations, batch_size))
    try:
        with open(rundir / "stdout.log", "wb") as out:
            proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=out, stderr=subprocess.STDOUT)
            TRAIN["proc"] = proc
            while proc.poll() is None:
                TRAIN.update(read_progress(rundir))
                time.sleep(0.5)
            TRAIN.update(read_progress(rundir), exitcode=proc.returncode)
            log("官方训练结束，退出码 %s，checkpoint %s" % (proc.returncode, latest_ckpt(rundir)))
    except Exception as e:
        TRAIN["error"] = str(e)
        log("官方训练异常：%s" % e)
    finally:
        TRAIN["running"] = False
        TRAIN["proc"] = None


def run_export(opt):
    EXPORT.update(running=True, output="", error=None)
    ckpt = opt.get("checkpoint") or (latest_ckpt(TRAIN["rundir"]) if TRAIN["rundir"] else None)
    if not ckpt or not Path(ckpt).is_file():
        EXPORT.update(error="找不到 checkpoint，请先训练", running=False)
        return
    rundir = Path(ckpt).parent.parent
    cfg = rundir / "run_config.yaml"
    name = time.strftime("mix6_freestyle15_%Y%m%d-%H%M%S.bin.lz4")
    out = WEIGHTS / name
    cmd = [PY, str(REPO / "export.py"), "-p", ckpt, "-o", str(out),
           "--export_type", "bin-lz4", "--export_args", "{rule: freestyle, board_size: 15}",
           "--use_cpu"]
    if cfg.is_file():
        cmd = [PY, str(REPO / "export.py"), "-c", str(cfg), "-p", ckpt, "-o", str(out),
               "--export_type", "bin-lz4", "--export_args", "{rule: freestyle, board_size: 15}",
               "--use_cpu"]
    log("导出引擎权重：%s（序列化 37MB 权重约需 1-3 分钟）" % out.name)
    try:
        with open(WEIGHTS / (name + ".log"), "wb") as elog:
            proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=elog, stderr=subprocess.STDOUT)
            code = proc.wait(timeout=1800)
        if code != 0 or not out.is_file():
            raise RuntimeError("导出退出码 %s，详情见 %s.log" % (code, name))
        EXPORT["output"] = str(out)
        log("导出完成：%s (%d bytes)" % (out.name, out.stat().st_size))
    except Exception as e:
        EXPORT["error"] = str(e)
        log("导出失败：%s" % e)
    finally:
        EXPORT["running"] = False


def tail(path, n=40):
    p = Path(path)
    if not p.is_file():
        return []
    try:
        return p.read_text(encoding="utf-8", errors="ignore").strip().split("\n")[-n:]
    except Exception:
        return []


def status_obj():
    deps = {}
    for name in ("torch", "numpy", "accelerate", "lz4", "configargparse", "yaml", "tqdm", "pykeops"):
        deps[name] = bool(importlib.util.find_spec(name))
    prog = read_progress(TRAIN["rundir"]) if TRAIN["rundir"] else {}
    train_status = {k: v for k, v in TRAIN.items() if k != "proc"}
    train_status.update(prog)
    return {
        "ok": True,
        "service": "rapfi-official-trainer",
        "repo": str(REPO),
        "repo_ok": (REPO / "train.py").is_file(),
        "bridge": bool(GEN["error"] is None),
        "deps": deps,
        "data": {"train": len(list((DATA / "train").glob("*.bin"))),
                 "val": len(list((DATA / "val").glob("*.bin")))},
        "generate": dict(GEN),
        "train": train_status,
        "export": dict(EXPORT),
        "weights": [str(p) for p in sorted(WEIGHTS.glob("*.bin.lz4"), key=lambda p: -p.stat().st_mtime)[:10]],
        "last_checkpoint": latest_ckpt(TRAIN["rundir"]) if TRAIN["rundir"] else None,
        "log": tail(LOG_FILE, 12),
    }


class Handler(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._json({"ok": True})

    def do_GET(self):
        if self.path.startswith("/api/status"):
            return self._json(status_obj())
        if self.path.startswith("/api/log"):
            n = 40
            try:
                n = min(200, int(self.path.split("n=")[-1].split("&")[0]))
            except Exception:
                pass
            return self._json({"ok": True,
                               "service": tail(LOG_FILE, n),
                               "train": tail(TRAIN["log"], n),
                               "jsonl": tail(Path(TRAIN["rundir"]) / "training_log.jsonl", n)
                               if TRAIN["rundir"] else []})
        if self.path.startswith("/api/quit"):
            self._json({"ok": True, "bye": True})
            threading.Thread(target=lambda: (time.sleep(0.3), os._exit(0)), daemon=True).start()
            return
        return self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        log("POST " + self.path)
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception as e:
            return self._json({"ok": False, "error": "bad json: %s" % e}, 400)
        if self.path.startswith("/api/generate"):
            if GEN["running"]:
                return self._json({"ok": False, "error": "采样进行中"}, 409)
            threading.Thread(target=generate_data, args=(body,), daemon=True).start()
            return self._json({"ok": True, "started": True})
        if self.path.startswith("/api/train"):
            if TRAIN["running"]:
                return self._json({"ok": False, "error": "训练进行中"}, 409)
            threading.Thread(target=run_train, args=(body,), daemon=True).start()
            return self._json({"ok": True, "started": True})
        if self.path.startswith("/api/export"):
            if EXPORT["running"]:
                return self._json({"ok": False, "error": "导出进行中"}, 409)
            threading.Thread(target=run_export, args=(body,), daemon=True).start()
            return self._json({"ok": True, "started": True})
        if self.path.startswith("/api/reset"):
            # 只清运行状态（不删数据集/权重），便于页面开启新一轮全链路
            if TRAIN["running"] or GEN["running"] or EXPORT["running"]:
                return self._json({"ok": False, "error": "任务进行中，不能重置状态"}, 409)
            TRAIN.update(running=False, proc=None, iter=0, total=0, rundir="", log="",
                         error=None, exitcode=None)
            GEN.update(running=False, total=0, games=0, positions=0, error=None)
            EXPORT.update(running=False, output="", error=None)
            return self._json({"ok": True, "reset": True})
        if self.path.startswith("/api/stop"):
            proc = TRAIN.get("proc")
            if proc and proc.poll() is None:
                proc.terminate()
                return self._json({"ok": True, "stopping": True})
            return self._json({"ok": True, "stopping": False})
        if self.path.startswith("/api/open_dir"):
            try:
                os.startfile(str(WEIGHTS))
                return self._json({"ok": True})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)})
        return self._json({"ok": False, "error": "not found"}, 404)

    def log_message(self, fmt, *args):
        pass


def main():
    try:
        urllib.request.urlopen("http://127.0.0.1:%d/api/status" % PORT, timeout=1).read()
        log("already running on port %d; exit" % PORT)
        return
    except Exception:
        pass
    ok = ensure_repo()
    log("Rapfi 官方训练器服务 on http://127.0.0.1:%d" % PORT)
    log("训练器目录：%s · 就绪=%s" % (REPO, ok))
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
