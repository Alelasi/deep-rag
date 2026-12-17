# 部署到 Streamlit Community Cloud（零成本演示站）

目标：提供免登录、点开即可交互体验的只读在线问答入口。
成本 0 元。不需要服务器、不需要信用卡。
不要指望它当日常工具：慢题 60 秒以上是常态，e2e 最近重跑 12/20。

## 1. 三个免费账号

| 账号 | 用在哪 | 免费性质 |
|---|---|---|
| GitHub | 已有 | — |
| Qdrant Cloud | 云端向量库 | 单节点 0.5 vCPU / 1GB 内存 / 4GB 磁盘，free forever，注册不要卡 |
| SiliconFlow | LLM 与 embedding | 部分模型长期免费，有限速 |

Qdrant Cloud 建集群时选 Free 档，建完在集群页拿两样东西：

- Cluster URL（形如 `https://xxxx.eu-central.aws.cloud.qdrant.io:6333`）
- API Key

## 2. 把本地向量库推上云

本地已经有了：`qdrant_storage` 约 590MB，collection 名是 `general_kb`。免费层磁盘 4GB，装得下。

在 cmd 里执行下面几行（PowerShell 用同样的变量名自行设置）：

```cmd
set DATA_SOURCE=qdrant
set QDRANT_LOCAL_PATH=./qdrant_storage
set QDRANT_COLLECTION=general_kb
set QDRANT_CLOUD_URL=https://xxxx.cloud.qdrant.io:6333
set QDRANT_CLOUD_KEY=你的key
python scripts/seed_qdrant_cloud.py
```

脚本不读 `.env`，只认进程环境变量，必须在同一个命令行窗口里先 set 再跑。它按 uuid 推点，重复跑会覆盖同名点，不会重复堆积。

推完去 Qdrant 控制台看 collections，`general_kb` 的 points 数应该和本地一致。

## 3. Streamlit Cloud 部署

1. 打开 share.streamlit.io，用 GitHub 登录
2. Create app，选仓库 `Alelasi/deep-rag`，branch 选 `main`，Main file path 填 `app.py`
3. 点 Advanced settings：
   - Python 版本选 3.12
   - **Requirements file 填 `requirements-cloud.txt`**（最容易漏，漏了会装全量依赖，构建大概率超时）
4. Secrets 框里粘下面这段，值换成你自己的：

```toml
LLM_BACKEND = "siliconcloud"
LLM_MODEL = "THUDM/GLM-Z1-9B-0414"
SILICONFLOW_API_KEY = "sk-你的key"

QDRANT_MODE = "cloud"
QDRANT_CLOUD_URL = "https://xxxx.cloud.qdrant.io:6333"
QDRANT_CLOUD_KEY = "你的qdrantkey"
QDRANT_COLLECTION = "general_kb"
```

5. 点 Deploy。首次构建 8 到 15 分钟，要下 180MB 的 CPU 版 torch 和 400MB 的 embedding 模型。构建日志在右上角齿轮里的 View logs。

Secrets 会被 Streamlit 同时注入运行环境，现有代码用 `os.getenv` 能直接读到。万一读不到，见第 8 节。

## 4. 让演示站不休眠

`.github/workflows/wake.yml` 已经写好：每 11 小时访问一次，卡在 12 小时休眠阈值之前，顺便 ping 一次 Qdrant（免费集群闲置 1 周会被挂起）。

去仓库 Settings 配三样：

- Variables 里新建 `STREAMLIT_APP_URL`，值填你的 `https://子域.streamlit.app`
- Secrets 里新建 `QDRANT_CLOUD_URL`
- Secrets 里新建 `QDRANT_CLOUD_KEY`

配完去 Actions 页面选 keep-demo-awake，点 Run workflow 手动跑一次，日志里两个路径都应该是 HTTP 200。

公开仓库的 Actions 不计分钟数，完全免费。cron 有排队延迟，11 小时留的余量就是给它。

## 5. 验收清单

- [ ] 点开链接，30 秒内出页面（首次是冷启动）
- [ ] 问一个库里有答案的问题，返回带出处的回答
- [ ] 问一个库里没有的问题，返回拒答而不是编造
- [ ] 统计页或系统信息里 collection points 不为 0
- [ ] Actions 手动跑一次，两个 curl 都 200

## 6. 常见错误

| 现象 | 原因 | 处理 |
|---|---|---|
| 构建卡在 Installing dependencies 超过 20 分钟 | Requirements file 没填，装到了 CUDA 版 torch | Advanced settings 里确认 requirements-cloud.txt |
| 构建成功但一打开就崩 | 内存超 2.7GB | 看 Logs，把 embedding 换远程 API，见 requirements-cloud.txt 末尾注释 |
| 页面能开但所有问题都拒答 | 云端 collection 是空的 | 回第 2 步，确认 points 不为 0 |
| 显示 Yes, get this app back up | 休眠了 | 唤醒任务没跑或 URL 填错，查 Actions 日志 |
| 第一次点开一直转圈 | 冷启动加载模型 | 正常，30 到 60 秒，首页文案已说明 |
| 403 Forbidden | 频繁重部署触发限流 | 等一小时再试，别连续点 Redeploy |

## 7. 维护

- Qdrant 免费集群闲置 1 周挂起、4 周删除。唤醒任务每天 ping，等于顺便续命。
- 改代码 push 到 main 会自动重建；依赖文件变动触发全量重装，更慢。
- 换 LLM 只改 Secrets 里的 `LLM_BACKEND` 和 `LLM_MODEL`，保存即重启。

## 8. Plan B：Secrets 读不到时

如果日志报 `QDRANT_CLOUD_URL` 未设置而 Secrets 明明填了，在 `app.py` 第 28 行 `import os` 之后加这段：

```python
# Streamlit Cloud 的 Secrets 不一定进 os.environ，这里兜一层
try:
    import streamlit as _boot
    for _k, _v in dict(_boot.secrets).items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass
```

位置必须在第一次 `from src` 导入之前，因为 config 模块在导入时就把环境变量读死了。提前 import streamlit 不影响 `st.set_page_config` 的顺序，它只是导入，不发命令。
