# Gomoku AI · Rapfi 分析与训练台

一个单页五子棋 AI 工作台：把**对弈**、**实时分析**和**权重训练**放进同一个浏览器页面。前端是纯 HTML/JS，后端由三个本地 Python 服务组成：Rapfi 原生引擎桥接、ResNet18 蒸馏服务、Rapfi 官方 NNUE 训练器服务。

> 本仓库不包含 Rapfi 引擎二进制，也不包含第三方训练器源码。请按下方步骤自行准备，许可见文末。

## 功能

- **三种模式**
  - **普通模式**：自由前进/后退，让 AI 走一手，计算平衡点（balance move）。
  - **人机模式**：玩家落子后 AI 自动回应。
  - **分析模式**：实时显示候选点胜率；玩家可落子、前进后退，AI 只分析不替你走。分析持续迭代加深（`max_depth = 2, 3, 4, ...`），不是只出一次浅层结果。
- **候选点可视化**：圆点大小/颜色按引擎胜率映射，支持 multi-PV 与热力图。
- **训练器**
  - Rapfi 自对弈采样 → `simple_binary` 数据集 → 官方 `pytorch-nnue-trainer` 的 `train.py` → `export.py` 导出 `bin-lz4` 引擎权重。
  - 另有 Alpha-SE 网络蒸馏实验线路：SE 注意力残差塔 + 空间策略头，参考 AlphaZero 风格；用 Rapfi 标注做监督训练，并用 8 向对称增强、经验回放、余弦学习率提升小样本效果。网络规模按硬件自适应。
- **纯本地**：所有数据留在你的机器上，页面只请求 `127.0.0.1`。

## 架构

```mermaid
flowchart LR
  UI[index.html<br/>单页工作台] -->|HTTP JSON| BR[rapfi_bridge :18766]
  UI -->|蒸馏采标/推理| RN[resnet18_distill :18767]
  UI -->|采样/训练/导出| OT[rapfi_official_trainer :18768]
  BR -->|Gomocup/YX 协议| ENG[RapfiEngine-*.exe]
  OT --> BR
  OT --> TR[third_party/pytorch-nnue-trainer<br/>train.py + export.py]
  TR --> W[bin-lz4 权重]
  RN --> C[resnet18_distill.pt]
```

细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)，HTTP 接口见 [docs/API.md](docs/API.md)。

## 目录结构

```
.
├── index.html                       # 主页面（单文件前端）
├── server/
│   ├── rapfi_bridge.py               # 18766：引擎桥接 + 托管前端页面
│   ├── resnet18_distill.py           # 18767：ResNet18 蒸馏服务
│   ├── rapfi_official_trainer.py     # 18768：官方训练器流水线服务
│   └── fcntl.py                      # Windows 下 PyKeOps 的 fcntl 兼容 shim
├── scripts/
│   ├── start-all.bat                 # Windows 一键启动三个服务
│   ├── start-resnet.bat
│   ├── setup-upstream.bat            # 克隆官方训练器
│   ├── setup-upstream.sh
│   └── start.sh
├── docs/
│   ├── ARCHITECTURE.md
│   └── API.md
├── .env.example
├── requirements.txt
└── LICENSE
```

## 快速开始（Windows）

### 1. 准备 Rapfi 引擎

把包含 `RapfiEngine-avx512vnni.exe` / `RapfiEngine-avx2.exe` 等变体的 `rapfi-native` 目录放到仓库的 `third_party/rapfi-native/`，或者设置环境变量：

```bat
set RAPFI_ENGINE_DIR=C:\path\to\rapfi-native
```

桥接会逐个变体做 300ms 真实搜索的 smoke test，自动选择本机可用且最快的变体。

### 2. 安装 Python 依赖

需要 Python 3.10+。桥接本身只用标准库；训练相关依赖：

```bat
python -m pip install -r requirements.txt
```

如果只需要页面/引擎分析，可以跳过这一步。CPU 版 PyTorch 可按官方索引安装，例如 `pip install torch --index-url https://download.pytorch.org/whl/cpu`。

### 3. 获取官方 NNUE 训练器（仅训练时需要）

```bat
scripts\setup-upstream.bat
```

或者手动：

```bat
git clone --depth 1 https://github.com/dhbloo/pytorch-nnue-trainer.git third_party\pytorch-nnue-trainer
cd third_party\pytorch-nnue-trainer
python -m pip install .
```

这一步会编译数据集管道的 C++ 扩展，需要本机有 C++ 编译器。`server/fcntl.py` 会自动复制到运行副本，解决 Windows 上 PyKeOps 无条件 import `fcntl` 的问题。

### 4. 启动

双击 `scripts\start-all.bat`，或命令行运行。它会启动 ResNet18 与官方训练器两个后台服务，并在前台运行桥接。浏览器会自动打开：

```
http://127.0.0.1:18766/
```

8080/3000 之类的前端端口不需要；页面由桥接直接托管。

### 5. 训练权重

在页面的训练器面板选择 **Rapfi 官方训练器**，点击开始。流程是：

1. `/api/reset` 清空运行状态（不删数据集与权重）
2. `/api/generate` 通过桥接让 Rapfi 自对弈，生成 `simple_binary` 训练/验证集
3. `/api/train` 调用官方 `train.py` 训练 `mix6` NNUE
4. `/api/export` 调用官方 `export.py` 导出 `bin-lz4` 权重

产物默认位于：

- Windows：`%LOCALAPPDATA%\GomokuAI\rapfi-weights\`
- 其他系统：`~/.local/share/gomoku-ai/rapfi-weights/`

把导出的权重按 Rapfi 引擎的 `config.toml` 要求放入引擎目录即可由引擎加载。

## 环境变量

| 变量 | 作用 | 默认值 |
| --- | --- | --- |
| `PYTHON` | 启动脚本使用的 Python 解释器 | PATH 中的 `python` |
| `RAPFI_ENGINE_DIR` | Rapfi 引擎 `rapfi-native` 目录 | `third_party/rapfi-native` |
| `GOMOKU_HTML` | 覆盖桥接托管的页面路径 | 仓库根目录 `index.html` |
| `GOMOKU_DATA_DIR` | 数据集/运行目录/权重根目录 | `%LOCALAPPDATA%\GomokuAI` 或 `~/.local/share/gomoku-ai` |
| `RAPFI_TRAINER_DIR` | 官方 `pytorch-nnue-trainer` 源码目录 | `third_party/pytorch-nnue-trainer` |
| `RAPFI_BRIDGE_URL` | 官方训练器服务访问桥接的地址 | `http://127.0.0.1:18766` |
| `RESNET_CKPT` | ResNet18 checkpoint 路径 | `server/resnet18_distill.pt` |

端口固定为 18766 / 18767 / 18768，前端按这些地址直连。

## 已知限制

- Rapfi 引擎二进制按你本机 CPU 指令集选择变体，仓库不提供二进制，也不保证在非 Windows 平台可直接运行引擎（桥接代码本身已做跨平台兼容）。
- 训练产物（数据集、checkpoint、37MB 左右的 bin-lz4 权重）体积较大，已加入 `.gitignore`，不会污染仓库。
- 分析模式的迭代加深依赖桥接的 `max_depth` 参数；旧版桥接会忽略该参数并卡在浅层，请使用本仓库的 `server/rapfi_bridge.py`。

## 许可与致谢

- 本仓库原创代码：**MIT**，详见 [LICENSE](LICENSE)。
- **Rapfi** 原生引擎：第三方项目，二进制未随本仓库分发，请遵循其自身许可。
- **pytorch-nnue-trainer**：来自 [dhbloo/pytorch-nnue-trainer](https://github.com/dhbloo/pytorch-nnue-trainer)，本仓库仅通过脚本调用，不复制其源码，其许可以其仓库为准。
- 分析交互参考了 [Meter Gomoku calc](https://xiaoxu4452.github.io/Meter-Gomoku/calc/) 的选点呈现思路。

本项目与上述项目官方无隶属关系。
