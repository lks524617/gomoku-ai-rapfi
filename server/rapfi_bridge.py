# -*- coding: utf-8 -*-
"""
Rapfi 本地桥接服务：把原生 Rapfi 引擎 (Gomocup/YX 协议) 暴露为 HTTP JSON API，
供浏览器端的五子棋分析/训练台调用。仅使用 Python 标准库。
"""
import os, sys, json, re, math, time, threading, subprocess, queue, select, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 18766


def _detect_engine_dir():
    """定位 rapfi-native：环境变量 > 仓库内置 > 桌面最新版 Meter Gomoku。"""
    env = os.environ.get("RAPFI_ENGINE_DIR", "").strip()
    if env:
        p = os.path.abspath(os.path.expanduser(env))
        if os.path.isdir(p):
            return p
    for p in (os.path.join(HERE, "third_party", "rapfi-native"),
              os.path.join(HERE, "rapfi-native")):
        if os.path.isdir(p):
            return p
    desk = os.path.join(os.path.expanduser("~"), "Desktop")
    # 用户指定的最新版优先
    preferred = os.path.join(desk, "Meter Gomoku New v4.52", "rapfi-native")
    if os.path.isdir(preferred):
        return preferred
    # 其余按引擎文件修改时间选最新
    cands = []
    try:
        for name in os.listdir(desk):
            if "Meter Gomoku" not in name:
                continue
            p = os.path.join(desk, name, "rapfi-native")
            exe = os.path.join(p, "RapfiEngine-avx2.exe")
            if os.path.isdir(p) and os.path.isfile(exe):
                cands.append((os.path.getmtime(exe), p))
    except Exception:
        pass
    if cands:
        cands.sort(reverse=True)
        return cands[0][1]
    return os.path.join(desk, "Meter Gomoku4.516", "rapfi-native")


ENGINE_DIR = _detect_engine_dir()
VARIANTS = ["avx512vnni", "avxvnni", "avx512", "avx2", "sse"]

DESK = r"C:\Users\Administrator\Desktop"

def find_html():
    """Locate the Rapfi-integrated gomoku page.
       The page may live in the desktop root or a subfolder (e.g. 新建文件夹 (2));
       prefer a file that actually contains the RapfiBridge marker."""
    import glob
    cands = [
        os.path.join(DESK, "五子棋AI-v4.2.html"),
        os.path.join(DESK, "新建文件夹 (2)", "五子棋AI-v4.2.html"),
        os.path.join(DESK, "五子棋AI-训练一体化.html"),
    ]
    for pat in (os.path.join(DESK, "*.html"),
                os.path.join(DESK, "*", "*.html")):
        for f in glob.glob(pat):
            if "五子棋AI" in os.path.basename(f) and f not in cands:
                cands.append(f)
    for f in cands:
        if not os.path.isfile(f):
            continue
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                if "RapfiBridge" in fh.read():
                    return f
        except Exception:
            pass
    for f in cands:
        if os.path.isfile(f):
            return f
    return os.path.join(DESK, "五子棋AI-v4.2.html")

HTML_FILE = find_html()

# ---------------- 工具 ----------------
def log(*a):
    print("[rapfi-bridge]", *a, flush=True)

_THROTTLE = {}
def log_throttled(key, *a, every=8.0):
    """同类提示限频，避免刷新页面/断开连接时刷满整个窗口。"""
    now = time.time()
    if now - _THROTTLE.get(key, 0) < every:
        return
    _THROTTLE[key] = now
    log(*a)

COORD_RE = re.compile(r'^\s*(\d{1,2})\s*,\s*(\d{1,2})\s*$')
def parse_coord(line):
    m = COORD_RE.match(line)
    return (int(m.group(1)), int(m.group(2))) if m else None

# config.toml 使用 coord_conversion_mode = "flipY_X"。
# 协议坐标 (px,py) -> 内部 (x,y) = (py, 14-px)；内部 -> 协议 = (14-y, x)。
SIZE = 15
def internal_to_protocol(x, y):
    """内部棋盘坐标 -> Rapfi 协议坐标（flipY_X）"""
    return (SIZE - 1 - y, x)
def protocol_to_internal(px, py):
    """Rapfi 协议坐标 -> 内部棋盘坐标（flipY_X）"""
    return (py, SIZE - 1 - px)

# 字母坐标（如 H8 -> x=7,y=7），MESSAGE 里的 PV 用这种格式
LBL_RE = re.compile(r'^([A-Oa-o])(\d{1,2})$')
def label_to_internal(tok):
    m = LBL_RE.match(tok.strip())
    if not m:
        return None
    x = ord(m.group(1).upper()) - ord('A')
    y = int(m.group(2)) - 1
    if 0 <= x < SIZE and 0 <= y < SIZE:
        return (x, y)
    return None

# 实测 config.toml 的 ScalingFactor=116.37，Eval -7 对应 WDL 48.50%，与 sigmoid 完全吻合
SCALE = 116.37
def eval_to_wr(ev):
    """把引擎 Eval（行棋方视角分值）转成胜率 0..1。"""
    if ev is None:
        return 0.5
    try:
        return 1.0 / (1.0 + math.exp(-float(ev) / SCALE))
    except Exception:
        return 0.5

# ---------------- 引擎封装 ----------------
class RapfiEngine:
    def __init__(self):
        self.lock = threading.RLock()
        self.proc = None
        self.q = queue.Queue()
        self.reader = None
        self.variant = None
        self.exe = None
        self.gui = False
        self.messages = []
        self.last_wr = None
        self.last_score = None
        self.last_pv = []
        self.alive = False

    def _exe_candidates(self):
        """优先真实引擎（*-real.exe）；外壳 StyleProxy 会用棋风模型改写选点，
           并且强制多 PV / 额外候选，既降速又改变引擎原本的判断。"""
        for v in VARIANTS:
            for name in ("RapfiEngine-%s-real.exe" % v, "RapfiEngine-%s.exe" % v):
                exe = os.path.join(ENGINE_DIR, name)
                if os.path.isfile(exe):
                    yield v, exe

    def _pick_variant(self):
        """按 NOTICE.txt 的建议：对每个变体做一次真实 300ms 搜索作为 smoke test。
           仅 ABOUT 存活不够——avx512vnni 曾通过 ABOUT 却在搜索时 SIGILL。
           关键：测试进程必须在拿到坐标后彻底结束，再用全新进程正式启动。
           旧实现复用测试进程，中心测试子 7,7 因 RESTART 时搜索未停而残留，
           导致后续所有局面被多算一颗黑子、误判成 +M15 必胜（棋力假象）。"""
        for v, exe in self._exe_candidates():
            p = None
            try:
                p = subprocess.Popen([exe], cwd=ENGINE_DIR,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True,
                                     bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                q2 = queue.Queue()
                def rd(stream):
                    try:
                        for line in stream: q2.put(line.rstrip("\r\n"))
                    except Exception: pass
                th = threading.Thread(target=rd, args=(p.stdout,), daemon=True)
                th.start()
                for cmd in ["INFO RULE 0", "INFO TIMEOUT_TURN 150", "START 15", "BOARD\n7,7,1\nDONE"]:
                    p.stdin.write(cmd + "\n"); p.stdin.flush()
                deadline = time.time() + 3.0
                got = False
                while time.time() < deadline:
                    try:
                        ln = q2.get(timeout=max(0.05, deadline - time.time()))
                    except queue.Empty:
                        break
                    if p.poll() is not None:
                        break
                    if parse_coord(ln):
                        got = True
                        break
                if got and p.poll() is None:
                    # 测试进程立即销毁，绝不把带测试子的进程交给正式对局。
                    try: p.kill(); p.wait(timeout=1)
                    except Exception: pass
                    self.exe, self.variant = exe, v
                    log("using variant", v, "(300ms smoke test passed, fresh process will start)")
                    return True
                log("variant", v, os.path.basename(exe), "failed smoke test (rc=%s)" % p.poll())
                try: p.kill()
                except Exception: pass
            except Exception as e:
                log("variant", v, "failed:", e)
                if p:
                    try: p.kill()
                    except Exception: pass
        return False

    def _drain(self):
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def _reader_loop(self):
        try:
            for line in self.proc.stdout:
                self.q.put(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            self.q.put("__EOF__")

    def start(self):
        with self.lock:
            if self.alive:
                return True
            if not self._pick_variant():
                log("no usable Rapfi variant found")
                return False
            # 全新进程，棋盘从空白 START 15 开始，杜绝 smoke test 残留子。
            try:
                self.proc = subprocess.Popen([self.exe], cwd=ENGINE_DIR,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except Exception as e:
                log("engine start failed:", e)
                return False
            self.q = queue.Queue()
            self.reader = threading.Thread(target=self._reader_loop, daemon=True)
            self.reader.start()
            self.gui = True
            th = int(getattr(self, "threads", 0) or 0)
            if th <= 0:
                th = os.cpu_count() or 4
            th = max(1, min(64, th))
            hmb = max(16, int(getattr(self, "hash_mb", 512) or 512))
            rl = int(getattr(self, "rule", 0) or 0)
            pd = int(getattr(self, "ponder", 0) or 0)
            self.threads, self.hash_mb, self.rule, self.ponder = th, hmb, rl, pd
            self._send_nowait("YXSHOWINFO")
            self._send_nowait("INFO RULE %d" % rl)
            self._send_nowait("INFO HASH_SIZE %d" % (hmb * 1024))
            self._send_nowait("INFO THREAD_NUM %d" % th)
            self._send_nowait("INFO TIMEOUT_TURN 1000")
            self._send_nowait("INFO PONDERING %d" % pd)
            self._send_nowait("INFO SHOW_DETAIL 3")
            self._send_nowait("START 15")
            self._send_nowait("RESTART")
            log("config threads=%d hash=%dMB rule=%d ponder=%d" % (th, hmb, rl, pd))
            self._drain()
            time.sleep(0.15)
            self.alive = True
            log("engine started:", self.variant, os.path.basename(self.exe))
            return True

    def _send_nowait(self, s):
        try:
            self.proc.stdin.write(s + "\n"); self.proc.stdin.flush()
        except Exception as e:
            log("send failed:", e)

    def _read_for(self, timeout):
        """收集输出直到读到走法坐标；返回 (coords, messages)。"""
        coords, msgs = [], []
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self.q.get(timeout=max(0.02, end - time.time()))
            except queue.Empty:
                break
            if line == "__EOF__":
                self.alive = False
                break
            c = parse_coord(line)
            if c:
                coords.append(c)
                # 一次思考通常只输出一个主走法坐标（Swap2 才会两个）
                break
            if line:
                msgs.append(line)
        return coords, msgs

    def _read_all_coords(self, timeout, want=5):
        """读取多行坐标（YXNBEST 多候选 / BALANCE），收满 want 或静默即返回。"""
        coords, msgs = [], []
        quiet_deadline = time.time() + timeout
        while time.time() < quiet_deadline and len(coords) < want:
            try:
                line = self.q.get(timeout=max(0.02, quiet_deadline - time.time()))
            except queue.Empty:
                break
            if line == "__EOF__":
                self.alive = False
                break
            c = parse_coord(line)
            if c:
                coords.append(c)
                quiet_deadline = time.time() + 0.35  # 收到候选后给后续候选留一点时间
            elif line:
                msgs.append(line)
        return coords, msgs

    def _parse_messages(self, msgs):
        """解析 Rapfi 输出（SHOW_DETAIL 3 实测格式）。返回:
             (winrate, score, depth, pv_internal, candidates_internal)
           结构化块（优先）:
             INFO PV 0 / INFO EVAL -328 / INFO WINRATE 0.0563 /
             INFO BESTLINE 8,7 9,6 / INFO DEPTH 2 / INFO SELDEPTH 3 / INFO PV DONE
           兼容 MESSAGE:
             MESSAGE (1) -328 | 2-3 | H7 G6   （PV 用字母坐标）
             MESSAGE Depth 11-18 | Eval -277 | ...
        """
        # ---- 1) 结构化 INFO PV 块 ----
        blocks = []
        cur = None
        for ln in msgs:
            s = ln.strip()
            if s.startswith("INFO PV ") and s[8:].strip() != "DONE":
                try:
                    idx = int(s[8:].strip())
                except ValueError:
                    continue
                cur = {"idx": idx}
                continue
            if s == "INFO PV DONE":
                if cur is not None:
                    blocks.append(cur); cur = None
                continue
            if cur is None:
                continue
            if s.startswith("INFO EVAL "):
                ev = s.split()[-1]
                try:
                    cur["score"] = int(ev)
                except ValueError:
                    # 杀棋分值形如 +M15 / -M15，映射为大分值供显示与胜率归一化
                    mm = re.match(r'^([+-])M(\d+)$', ev)
                    if mm:
                        sign = 1 if mm.group(1) == '+' else -1
                        cur["score"] = sign * (30000 - int(mm.group(2)) * 100)
            elif s.startswith("INFO WINRATE "):
                try: cur["wr"] = float(s.split()[-1])
                except ValueError: pass
            elif s.startswith("INFO BESTLINE "):
                cells = []
                for tok in s[len("INFO BESTLINE "):].split():
                    m = re.match(r'^(\d{1,2}),(\d{1,2})$', tok)
                    if m:
                        cells.append(list(protocol_to_internal(int(m.group(1)), int(m.group(2)))))
                cur["pv"] = cells
            elif s.startswith("INFO SELDEPTH "):
                try: cur["depth"] = int(s.split()[-1])
                except ValueError: pass

        wr, score, depth, pv, candidates = None, None, None, [], []
        # 每个候选点的独立信息（棋盘逐点胜率显示用）
        #   [{"x":x,"y":y,"wr":0..1,"score":int,"depth":int,"pv":[[x,y],...]}]
        cands = []

        if blocks:
            # 取最大 SELDEPTH 的那批块（最终一轮），按 idx 排序
            maxd = max((b.get("depth", 0) for b in blocks), default=0)
            final_blocks = sorted([b for b in blocks if b.get("depth", 0) == maxd],
                                  key=lambda b: b["idx"])
            best = final_blocks[0] if final_blocks else blocks[-1]
            wr = best.get("wr")
            score = best.get("score")
            depth = best.get("depth")
            pv = best.get("pv", [])
            candidates = [b["pv"][0] for b in final_blocks if b.get("pv")]
            for b in final_blocks:
                if not b.get("pv"):
                    continue
                cw = b.get("wr")
                if cw is None:
                    cw = eval_to_wr(b.get("score"))
                cands.append({"x": b["pv"][0][0], "y": b["pv"][0][1],
                              "wr": cw, "score": b.get("score"),
                              "depth": b.get("depth") or depth,
                              "pv": b["pv"]})
        else:
            # ---- 2) MESSAGE 兼容解析 ----
            cand_by_rank = {}
            last_eval = None
            last_wr_line = None
            for ln in msgs:
                s = ln.strip()
                if s.startswith("MESSAGE "):
                    s = s[len("MESSAGE "):]
                m = re.match(r'^\((\d+)\)\s+(-?\d+)\s*\|\s*([\d\-]+)\s*\|\s*(.+)$', s)
                if m:
                    rank = int(m.group(1)); sc = int(m.group(2))
                    cells = [c for c in (label_to_internal(t) for t in m.group(4).split()) if c]
                    cand_by_rank[rank] = {"score": sc, "pv": cells}
                    continue
                me = re.search(r'\bEval\s+(-?\d+)', s)
                if me: last_eval = int(me.group(1))
                mw = re.search(r'WINRATE\s+(0?\.\d+|1(?:\.0+)?)', s, re.I)
                if mw: last_wr_line = float(mw.group(1))
                md = re.search(r'\bDepth\s+([\d\-]+)', s)
                if md:
                    try: depth = int(md.group(1).split('-')[-1])
                    except ValueError: pass
            score = last_eval
            wr = last_wr_line
            if 1 in cand_by_rank:
                pv = cand_by_rank[1]["pv"]
            for r in sorted(cand_by_rank):
                it = cand_by_rank[r]
                if not it["pv"]:
                    continue
                candidates.append(it["pv"][0])
                cw = eval_to_wr(it.get("score"))
                cands.append({"x": it["pv"][0][0], "y": it["pv"][0][1],
                              "wr": cw, "score": it.get("score"),
                              "depth": depth, "pv": it["pv"]})

        if score is not None and wr is None:
            wr = eval_to_wr(score)
        if wr is None:
            wr = 0.5
        self.last_wr, self.last_score, self.last_pv = wr, score, pv
        return {"wr": wr, "score": score, "depth": depth,
                "pv": pv, "candidates": candidates, "cands": cands}

    def set_board(self, board, side, no_search=False):
        """board: 15x15, 0空 1黑 2白；side: 1=引擎执黑 2=引擎执白。
           no_search=True 时用 YXBOARD（只设棋盘、不触发搜索），供 YXNBEST/BALANCE 使用。

           关键：Rapfi 的 BOARD 指令用「最后一颗子是谁下的」判断轮到谁走。
           旧实现按行优先罗列，最后一颗常常是引擎自己的子，引擎于是以为
           对手要走，按错误行棋方搜索，出现 +M15 假杀棋和明显弱手。
           这里把对手的子（值 2）固定放在末尾，保证引擎按正确行棋方搜索。"""
        own_lines, opp_lines = [], []
        for y in range(15):
            for x in range(15):
                v = board[y][x]
                if not v:
                    continue
                px, py = internal_to_protocol(x, y)
                if v == side:
                    own_lines.append("%d,%d,1" % (px, py))
                else:
                    opp_lines.append("%d,%d,2" % (px, py))
        lines = own_lines + opp_lines
        head = "YXBOARD" if no_search else "BOARD"
        cmd = head + "\n" + "\n".join(lines) + "\nDONE"
        self._send_nowait(cmd)

    def status(self, ensure_started=True):
        """非阻塞状态查询：正在搜索时立即返回当前快照，绝不排队等锁。
           之前 /api/status 会 get 引擎锁，长搜索期间前端轮询全部卡住，
           浏览器断开后写响应就抛 WinError 10053。"""
        got = self.lock.acquire(blocking=False)
        if not got:
            return {"ok": True, "busy": True, "alive": bool(self.alive),
                    "variant": self.variant, "threads": getattr(self, "threads", 0),
                    "hash_mb": getattr(self, "hash_mb", 512),
                    "rule": getattr(self, "rule", 0)}
        try:
            if ensure_started and not self.alive:
                self.start()
            return {"ok": True, "busy": False, "alive": bool(self.alive),
                    "variant": self.variant, "threads": getattr(self, "threads", 0),
                    "hash_mb": getattr(self, "hash_mb", 512),
                    "rule": getattr(self, "rule", 0)}
        finally:
            self.lock.release()

    def search(self, board, side, time_ms=1000, top_n=1, balance=None,
               threads=None, hash_mb=None, rule=None, max_depth=None, ponder=None):
        """对外入口：任何内部异常都不再向上抛，避免 HTTP 层二次写响应报 10053。"""
        try:
            return self._search_locked(board, side, time_ms, top_n, balance,
                                       threads, hash_mb, rule, max_depth, ponder)
        except Exception as e:
            log("search failed:", repr(e))
            try:
                self._recover()
            except Exception:
                pass
            return {"ok": False, "error": "engine error: %s" % e}

    def _recover(self):
        """引擎异常/管道破损后重置，下一次请求会重新做 smoke test 选变体启动。"""
        with self.lock:
            log("recovering engine ...")
            try:
                if self.proc:
                    self._send_nowait("STOP")
                    self.proc.kill()
            except Exception:
                pass
            self.proc, self.exe, self.reader = None, None, None
            self.alive = False
            self.variant = None
            self.q = queue.Queue()

    def _search_locked(self, board, side, time_ms=1000, top_n=1, balance=None,
                       threads=None, hash_mb=None, rule=None, max_depth=None, ponder=None):
        with self.lock:
            th_old = int(getattr(self, "threads", 0) or 0)
            th_new = max(1, min(64, int(threads))) if threads else th_old
            hb_old = int(getattr(self, "hash_mb", 512) or 512)
            hb_new = max(16, int(hash_mb)) if hash_mb else hb_old
            self.threads, self.hash_mb = th_new, hb_new
            rule_changed = False
            if rule is not None and int(rule) != int(getattr(self, "rule", 0)):
                self.rule = int(rule)
                rule_changed = True
            if ponder is not None:
                self.ponder = int(ponder)
            if not self.alive and not self.start():
                return {"ok": False, "error": "Rapfi 引擎未就绪"}
            self._drain()
            # 关闭思考中可能残留的 ponder
            self._send_nowait("STOP")
            need_restart = False
            if th_new != th_old:
                self._send_nowait("INFO THREAD_NUM %d" % th_new)
                need_restart = True
                log("threads ->", th_new)
            if hb_new != hb_old:
                self._send_nowait("INFO HASH_SIZE %d" % (hb_new * 1024))
                need_restart = True
            if ponder is not None:
                self._send_nowait("INFO PONDERING %d" % self.ponder)
            # 关键修复：分析模式逐层加深会下发浅 max_depth，若后续搜索不重置，
            # 引擎会永久停留在浅深度（棋力骤降）。因此每次搜索都显式下发该指令。
            md = max(1, min(99, int(max_depth))) if max_depth else 99
            self._send_nowait("INFO MAX_DEPTH %d" % md)
            if rule_changed:
                self._send_nowait("INFO RULE %d" % self.rule)
                need_restart = True
            if need_restart:
                # Rapfi 修改线程/哈希/规则后需要 RESTART 才彻底重建线程池；
                # set_board 紧随其后重建棋盘，所以重置是安全的。
                self._send_nowait("RESTART")
            self._send_nowait("INFO TIMEOUT_TURN %d" % max(50, int(time_ms)))
            multi = bool(balance) or top_n > 1
            self.set_board(board, side, no_search=multi)
            msgs_all = []
            timeout = max(4.0, time_ms / 1000.0 * 6)
            if balance == 1:
                self._send_nowait("YXBALANCEONE 0")
            elif balance == 2:
                self._send_nowait("YXBALANCETWO 0")
            elif top_n > 1:
                self._send_nowait("YXNBEST %d" % top_n)
            if multi:
                # YXNBEST/BALANCE：连续读多行坐标，直到收满 top_n 或队列静默
                coords, msgs = self._read_all_coords(timeout, want=top_n if top_n > 1 else 4)
            else:
                coords, msgs = self._read_for(timeout)
            msgs_all.extend(msgs)
            info = self._parse_messages(msgs_all)
            wr, score, depth, pv = info["wr"], info["score"], info["depth"], info["pv"]
            candidates = info["candidates"]
            cand_info = info["cands"]
            if not coords:
                return {"ok": False, "error": "引擎未在时限内返回走法", "messages": msgs_all[-12:]}
            def to_internal(c):
                ix, iy = protocol_to_internal(c[0], c[1])
                return [ix, iy]
            main_move = to_internal(coords[0])
            # YXNBEST 的多候选来自 MESSAGE 解析；把主走法放首位
            all_moves = [main_move]
            for c in candidates:
                cc = [c[0], c[1]]
                if cc != main_move and cc not in all_moves:
                    all_moves.append(cc)
            # MESSAGE 里的 PV 是字母坐标（已是内部坐标），无需再转换
            pv_i = [[p[0], p[1]] for p in pv]
            # 逐点候选信息：保证主走法在首位，且去重
            out_cands = []
            seen = set()
            out_cands.append({"x": main_move[0], "y": main_move[1],
                              "wr": wr, "score": score, "depth": depth,
                              "pv": pv_i or [main_move]})
            seen.add((main_move[0], main_move[1]))
            for c in cand_info:
                k = (c["x"], c["y"])
                if k in seen:
                    continue
                seen.add(k)
                out_cands.append(c)
            return {"ok": True, "move": main_move,
                    "all": all_moves[:max(top_n, 5)],
                    "winrate": wr, "score": score, "depth": depth,
                    "threads": self.threads, "hash_mb": self.hash_mb,
                    "pv": pv_i, "cands": out_cands, "messages": msgs_all[-20:]}

    def _collect_until(self, timeout):
        """收集输出行直到队列暂时为空或超时。"""
        out = []
        end = time.time() + timeout
        while time.time() < end:
            try:
                ln = self.q.get(timeout=max(0.02, end - time.time()))
            except queue.Empty:
                break
            if ln == "__EOF__":
                self.alive = False
                break
            out.append(ln)
        return out

    def probe(self):
        with self.lock:
            if not self.alive and not self.start():
                return {"ok": False, "error": "Rapfi 引擎未就绪"}
            self._drain()
            self._send_nowait("TRACESEARCH")
            lines = self._collect_until(0.4)
            return {"ok": True, "variant": self.variant, "messages": lines[-30:]}

    def heatmap(self, board, side, time_ms=600):
        """用 TRACEBOARD 的 NNUE Policy 自方矩阵生成每点评估（0..1，越大越有利于行棋方）。"""
        with self.lock:
            if not self.alive and not self.start():
                return {"ok": False, "error": "Rapfi 引擎未就绪"}
            self._drain()
            self._send_nowait("INFO TIMEOUT_TURN %d" % max(200, int(time_ms)))
            self.set_board(board, side, no_search=True)
            self._send_nowait("TRACEBOARD")
            lines = self._collect_until(max(2.0, time_ms / 1000.0 * 5))
            # 解析 "----------Policy------Self-----------" 之后的 15 行矩阵。
            # 实测每行格式：MESSAGE   -5    1  -19 ... [O] ... -5 1
            #   去掉 MESSAGE 前缀后，是 15 个格子值 + 末尾行号；[X]/[O] 为已落子点。
            def clean(ln):
                s = ln.rstrip("\r\n")
                return s[len("MESSAGE "):] if s.startswith("MESSAGE ") else s
            raw = None
            for i, ln in enumerate(lines):
                if "Policy" in clean(ln) and "Self" in clean(ln):
                    block = []
                    for j in range(i + 1, len(lines)):
                        s = clean(lines[j]).strip()
                        if not s:
                            continue
                        if "Policy" in s:      # 下一个段（Oppo）开始
                            break
                        if re.match(r'^A\s+B\s+C', s):   # 列标行
                            continue
                        toks = s.split()
                        # 去掉末尾行号（纯整数且行号 1..15）
                        if toks and re.fullmatch(r'\d{1,2}', toks[-1]) and 1 <= int(toks[-1]) <= 15:
                            toks = toks[:-1]
                        row = []
                        for t in toks:
                            if t in ("[X]", "[O]", "[x]", "[o]"):
                                row.append(None)   # 已落子，前端不显示
                            else:
                                try:
                                    row.append(float(t))
                                except ValueError:
                                    row.append(None)
                        if len(row) >= 15:
                            block.append(row[:15])
                            if len(block) == 15:
                                break
                    if len(block) == 15:
                        raw = block
                    break
            if not raw:
                return {"ok": False, "error": "未能解析 Policy 矩阵", "lines": lines[-25:]}
            # 归一化：忽略 None 与已落子点
            vals = [v for row in raw for v in row if v is not None]
            lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
            span = (hi - lo) or 1.0
            norm = [None if v is None else (v - lo) / span for row in raw for v in row]
            return {"ok": True, "raw": raw, "norm": norm, "side": side,
                    "lo": lo, "hi": hi}

ENGINE = RapfiEngine()

class BridgeServer(ThreadingHTTPServer):
    """收口所有未捕获异常：断连只记一行，不打整段 traceback。"""
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            log_throttled("srv_abort", "client closed connection — ignored")
        else:
            log("request error:", repr(exc))

# ---------------- HTTP ----------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _write(self, data, ctype, code=200):
        """统一的响应写出：浏览器刷新/关闭页面导致的断连属于常态，静默忽略即可。"""
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(data)
            return True
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # WinError 10053 / 10054：页面刷新时浏览器主动断开，不是桥接故障
            log_throttled("abort", "client aborted reply (page reload / closed tab) — ignored")
            return False
        except OSError as e:
            log_throttled("abort_os", "reply failed:", e)
            return False

    def _json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        return self._write(data, "application/json; charset=utf-8", code)

    def _html(self):
        try:
            with open(HTML_FILE, "r", encoding="utf-8") as f:
                data = f.read().encode("utf-8")
        except Exception as e:
            data = ("<h1>无法读取页面</h1><p>%s</p>" % e).encode("utf-8")
        return self._write(data, "text/html; charset=utf-8")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()

    def do_GET(self):
        try:
            self._get()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as e:
            log("GET failed:", repr(e))
            self._json({"ok": False, "error": str(e)}, 500)

    def _get(self):
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            return self._html()
        if path == "/api/status":
            # 非阻塞：引擎正在长搜索时立刻返回当前快照，不做排队
            st = ENGINE.status()
            st.update({"bridge": "1.4", "engine_dir": ENGINE_DIR,
                       "engine_version": "Rapfi 0.44.01",
                       "cpu_count": os.cpu_count(), "html": HTML_FILE})
            return self._json(st)
        if path == "/api/probe":
            return self._json(ENGINE.probe())
        if path == "/api/quit":
            # 供新版启动脚本接管端口：先回包，再关引擎退出
            self._json({"ok": True, "bye": True})
            def _bye():
                time.sleep(0.5)
                try:
                    if ENGINE.proc:
                        ENGINE.proc.kill()
                except Exception:
                    pass
                os._exit(0)
            threading.Thread(target=_bye, daemon=True).start()
            return
        return self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        try:
            self._post()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as e:
            log("POST failed:", repr(e))
            self._json({"ok": False, "error": str(e)}, 500)

    @staticmethod
    def _int(v, default=None):
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _board15(v):
        """兼容 15x15 嵌套棋盘与 225 长度扁平棋盘（训练器采标用扁平数组）。"""
        if isinstance(v, list) and len(v) == 225:
            if all(isinstance(x, (int, float)) for x in v):
                return [[int(v[y * 15 + x]) for x in range(15)] for y in range(15)]
        if isinstance(v, list) and len(v) == 15:
            if all(isinstance(row, list) and len(row) == 15 for row in v):
                return v
        return None

    def _post(self):
        path = urlparse(self.path).path
        try:
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n > 4 * 1024 * 1024:
                return self._json({"ok": False, "error": "body too large"}, 413)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception as e:
            return self._json({"ok": False, "error": "bad json: %s" % e}, 400)
        if not isinstance(body, dict):
            return self._json({"ok": False, "error": "bad body"}, 400)
        if path == "/api/search":
            board = body.get("board")
            if not isinstance(board, list) or len(board) != 15:
                return self._json({"ok": False, "error": "bad board"}, 400)
            res = ENGINE.search(board,
                                self._int(body.get("side"), 1) or 1,
                                max(100, self._int(body.get("time_ms"), 1000) or 1000),
                                max(1, self._int(body.get("top_n"), 1) or 1),
                                body.get("balance"),
                                threads=self._int(body.get("threads")),
                                hash_mb=self._int(body.get("hash_mb")),
                                rule=self._int(body.get("rule")),
                                max_depth=self._int(body.get("max_depth")),
                                ponder=self._int(body.get("ponder")))
            return self._json(res)
        if path == "/api/heatmap":
            board = body.get("board")
            if not isinstance(board, list) or len(board) != 15:
                return self._json({"ok": False, "error": "bad board"}, 400)
            try:
                res = ENGINE.heatmap(board,
                                     self._int(body.get("side"), 1) or 1,
                                     self._int(body.get("time_ms"), 600) or 600)
            except Exception as e:
                log("heatmap failed:", repr(e))
                res = {"ok": False, "error": str(e)}
            return self._json(res)
        if path == "/api/teacher":
            # 蒸馏采标批量接口：一次 HTTP 提交一批局面，减少前端往返开销。
            positions = body.get("positions")
            if not isinstance(positions, list) or not positions:
                return self._json({"ok": False, "error": "positions required"}, 400)
            if len(positions) > 64:
                return self._json({"ok": False, "error": "too many positions"}, 413)
            out = []
            for pos in positions:
                board = self._board15(pos.get("board")) if isinstance(pos, dict) else None
                if board is None:
                    out.append({"ok": False, "error": "bad position"})
                    continue
                out.append(ENGINE.search(
                    board,
                    self._int(pos.get("side"), 1) or 1,
                    max(100, self._int(pos.get("time_ms"), 400) or 400),
                    max(1, min(5, self._int(pos.get("top_n"), 3) or 3))))
            return self._json({"ok": True, "results": out})
        return self._json({"ok": False, "error": "not found"}, 404)

def main():
    log("bridge v1.4 (multi-pv cands + teacher batch) starting on http://127.0.0.1:%d" % PORT)
    log("engine dir:", ENGINE_DIR)
    if not os.path.isdir(ENGINE_DIR):
        log("WARNING: engine dir not found")
    ThreadingHTTPServer.allow_reuse_address = True

    def bind():
        return BridgeServer(("127.0.0.1", PORT), Handler)

    srv = None

    def wait_bind(tries=24):
        for _ in range(tries):
            try:
                return bind()
            except OSError:
                time.sleep(0.25)
        return None

    def ask_old_quit():
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/api/quit" % PORT, timeout=3).read()
            return True
        except Exception:
            return False

    def kill_port_owner():
        """老版本桥接没有 /api/quit，只能按端口找 PID 干掉，保证双击必然重启成功。"""
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            out = subprocess.check_output(["netstat", "-ano", "-p", "tcp"],
                                          creationflags=flags, text=True,
                                          errors="ignore", timeout=10)
        except Exception as e:
            log("netstat failed:", e)
            return False
        pids = set()
        key = ":%d" % PORT
        for ln in out.splitlines():
            u = ln.upper()
            if key in ln and "LISTENING" in u:
                parts = ln.split()
                if parts and parts[-1].isdigit():
                    pids.add(parts[-1])
        killed = False
        for pid in pids:
            if pid in ("0", str(os.getpid())):
                continue
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", pid],
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                               capture_output=True, timeout=10)
                log("killed stale listener pid", pid)
                killed = True
            except Exception:
                pass
        return killed

    try:
        srv = bind()
    except OSError as e:
        # 端口被占用：多半是上一次的黑色窗口还开着，自动接管并重启，避免继续跑旧代码
        log("port %d busy (%s) — stopping old bridge ..." % (PORT, e))
        if ask_old_quit():
            log("old bridge accepted quit")
        srv = wait_bind(12)
        if srv is None:
            log("old bridge did not exit — force killing listener on port %d" % PORT)
            kill_port_owner()
            srv = wait_bind(16)
        if srv is None:
            log("port %d still busy — 请关掉旧的黑色窗口后再双击启动。" % PORT)
            return
        log("new bridge bound and ready")
    def open_browser():
        time.sleep(0.8)
        try:
            webbrowser.open("http://127.0.0.1:%d/" % PORT)
            log("opened browser")
        except Exception as e:
            log("open browser failed:", e)
    if "--no-browser" not in sys.argv:
        threading.Thread(target=open_browser, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if ENGINE.proc:
            try:
                ENGINE.proc.stdin.write("END\n"); ENGINE.proc.stdin.flush()
                ENGINE.proc.terminate()
            except Exception:
                pass
        srv.server_close()

if __name__ == "__main__":
    main()
