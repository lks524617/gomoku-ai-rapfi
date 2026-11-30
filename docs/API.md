# HTTP API

所有服务只监听 `127.0.0.1`，并允许跨域访问（页面通过不同端口调用）。请求体为 JSON。

## 桥接服务 :18766

### `GET /`
返回 `index.html`。

### `GET /api/status`
返回引擎状态、桥接版本、引擎目录、页面路径等。非阻塞。

### `GET /api/probe`
引擎探测信息。

### `POST /api/search`

```json
{
  "board": [[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0], "... 共 15 行"],
  "side": 1,
  "time_ms": 1000,
  "top_n": 3,
  "balance": null,
  "threads": 0,
  "hash_mb": 512,
  "rule": 0,
  "max_depth": 4,
  "ponder": 0
}
```

- `board`：15×15，0 空、1 黑、2 白。
- `side`：1 黑、2 白。
- `max_depth`：限制引擎搜索深度，分析模式的迭代加深会逐轮递增该值。
- 返回：`ok`、`move`、`winrate`、`score`、`pv`、`candidates` 等。

### `POST /api/heatmap`

```json
{"board": [[...]], "side": 1, "time_ms": 600}
```

返回全盘候选点评估，用于热力图显示。

### `POST /api/teacher`
批量采标，一次最多 64 个局面：

```json
{
  "positions": [
    {"board": [[...]], "side": 1, "time_ms": 400, "top_n": 1},
    {"board": [0, 0, "... 共 225 个值"], "side": 2, "time_ms": 400, "top_n": 1}
  ]
}
```

`board` 支持 15×15 嵌套数组或 225 长度扁平数组。返回与 `positions` 等长的 `results` 数组。

### `GET /api/quit`
让桥接退出，供启动脚本接管端口。

## ResNet18 服务 :18767

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/status` | 模型状态、step/epoch、最近损失与准确率 |
| POST | `/api/train` | 提交一批标注样本进行训练 |
| POST | `/api/infer` | 策略/价值推理 |
| POST | `/api/reset` | 重置模型与 checkpoint |
| GET | `/api/quit` | 退出服务 |

## 官方训练器服务 :18768

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/status` | 依赖检查、数据文件数、生成/训练/导出状态、权重列表 |
| GET | `/api/log?n=40` | 服务日志、训练 stdout、训练 jsonl 日志尾部 |
| POST | `/api/generate` | 启动 Rapfi 自对弈采样，参数如 `{"games":8,"plies":12,"time_ms":200}` |
| POST | `/api/train` | 启动官方训练，参数如 `{"iterations":200,"batch_size":8,"model_type":"mix6"}` |
| POST | `/api/export` | 导出 bin-lz4，可传 `{"checkpoint":"..."}`，默认用最近 checkpoint |
| POST | `/api/reset` | 只清运行状态，不删数据集与权重 |
| POST | `/api/stop` | 终止当前训练进程 |
| POST | `/api/open_dir` | 打开权重目录（Windows） |
| GET | `/api/quit` | 退出服务 |

进行中的任务再次提交会返回 HTTP 409。
