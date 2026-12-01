# 架构说明

## 1. 前端（index.html）

单文件 HTML + IIFE，无构建步骤。页面内维护三种模式状态：

- `mode = 'normal' | 'pve' | 'analyze'`
- 分析模式用 `liveOn`、`liveSeq`、`deepToken`、`deepDepth` 控制一次局面下的连续迭代加深。局面签名变化时递增 `deepToken`，使旧的异步请求结果自动失效；每次搜索完成后把 `max_depth` 加一并立即调度下一轮，直到上限。
- 候选点胜率来自桥接返回的 NNUE policy 相对胜率；杀棋局面下不直接取反胜率，避免显示失真。

页面通过 `RapfiOfficialBridge` / `ResNetBridge` 暴露给 Blob iframe 调用，解决本地不同端口之间的跨域限制；三个服务均返回 `Access-Control-Allow-Origin: *`。

## 2. 桥接服务（server/rapfi_bridge.py, :18766）

把 Rapfi 的 Gomocup/YX 文本协议包装成 HTTP JSON。要点：

- 引擎目录由 `RAPFI_ENGINE_DIR` 指定；逐个变体启动并发送 `INFO RULE`、`START 15`、`BOARD ... DONE` 做真实 300ms smoke test，避免 AVX512 变体通过 `ABOUT` 却在搜索时 SIGILL。
- 坐标转换遵循引擎 `config.toml` 的 `coord_conversion_mode = "flipY_X"`：
  - 内部 → 协议：`(14 - y, x)`
  - 协议 → 内部：`(py, 14 - px)`
- 评估值到胜率：`sigmoid(Eval / 116.37)`，该缩放系数来自实测 config 的 `ScalingFactor`，Eval -7 对应约 48.50%。
- `/api/status` 为非阻塞快照，不获取搜索锁，避免长搜索期间前端轮询卡死。
- `/api/teacher` 同时接受 15×15 嵌套棋盘和 225 长度扁平棋盘，供训练器批量采标。
- 页面由桥接直接从 `index.html` 读取并返回；`GOMOKU_HTML` 可覆盖。

## 3. Alpha-SE 网络蒸馏服务（server/resnet18_distill.py, :18767）

- 参考 `iamlinxuhan/GomokuAI_ResNet18/network.py`：4 通道输入 + SE 注意力残差塔 + 1×1 卷积空间策略头，输出 225 维策略 logits 与 tanh 价值。
- 网络规模按硬件自适应（CPU / GPU 显存分档），可用 `RESNET_FILTERS`、`RESNET_BLOCKS`、`RESNET_SE` 等环境变量覆盖。
- 训练样本来自 `/api/teacher` 的 Rapfi 标注：策略目标是引擎走点，价值目标是引擎胜率；服务内维护有界经验回放，混合新旧样本训练。
- 8 向对称增强（旋转 + 翻转，策略坐标同步变换）、AdamW + 梯度裁剪 + 预热/余弦退火/热重启，CUDA 下启用 AMP。
- 带合法手掩码的交叉熵（少量 label smoothing）+ 价值回归；checkpoint 由 `RESNET_CKPT` 指定，保存结构参数、优化器状态、step/epoch/历史曲线，支持断点续训。
- 旧版 3 通道全局池化 checkpoint 会做有限层权重迁移，头部分量重新初始化；建议点「重置网络」以完整启用新结构。
- 这是一条实验线路，与官方 NNUE 训练流水线互不干扰。

## 4. 官方 NNUE 训练流水线（server/rapfi_official_trainer.py, :18768）

服务编排三步：

1. **采样**：调用桥接 `/api/search` 让 Rapfi 自对弈，写入 `simple_binary` 格式。
2. **训练**：调用官方 `train.py`，当前配置固定为 15 路 freestyle、`mix6` 模型、CPU 训练。
3. **导出**：调用官方 `export.py` 导出 `bin-lz4`，Rapfi 引擎可直接读取。

关键实现细节：

- `simple_binary` 的 move 编码为 `((x << 5) | y)`，x/y 均为 0..14；position 序列使用同一编码，否则数据集会越界。
- 数据集参数固定 `boardsizes: [15]`、`fixed_board_size: 15`、`rules: [freestyle]`，避免官方训练器在同一批次里混合不同棋盘尺寸导致形状错误。
- 导出子进程把 stdout/stderr 写日志文件再轮询，避免 `capture_output=True` 管道在 37MB 权重序列化期间阻塞。
- Windows 上 PyKeOps 会无条件 `import fcntl`，仓库自带 `server/fcntl.py` 空实现 shim，`ensure_repo()` 会复制到运行副本。
- 数据根目录：`GOMOKU_DATA_DIR` > `%LOCALAPPDATA%/GomokuAI` 或 `~/.local/share/gomoku-ai`。

## 5. 进程与端口

| 端口 | 服务 | 说明 |
| --- | --- | --- |
| 18766 | rapfi_bridge | 前台运行，托管页面，必须保持开启 |
| 18767 | resnet18_distill | 后台窗口，仅蒸馏时需要 |
| 18768 | rapfi_official_trainer | 后台窗口，仅训练时需要 |

`start-all.bat` 会按需拉起后台服务；重复启动时各服务自带端口检测/退出逻辑，桥接还会通过 `/api/quit` 或按端口查找进程接管旧实例。
