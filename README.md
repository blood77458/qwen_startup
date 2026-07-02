# Qwen3.6-35B-A3B MoE 本地推理部署

基于 **llama.cpp** 的 `llama-server`，在 **16GB 显存 + 32GB 内存** 的混合硬件上运行量化 MoE 模型：模型权重与 KV 缓存按策略拆分到 **GPU 显存** 与 **系统内存**，在有限硬件下尽量兼顾上下文长度与推理速度。

---

## 模型信息

| 项目 | 说明 |
|------|------|
| **模型名称** | Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive |
| **架构** | MoE（35B 总参数，每 token 约 3B 活跃参数） |
| **基础模型** | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| **Hugging Face 仓库** | [HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive](https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive) |
| **本目录使用的量化文件** | `Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf` |
| **量化格式** | Q4_K_M（约 4.88 BPW，约 **21 GB**） |
| **原生上下文** | 262K tokens |
| **多模态** | 支持文本 / 图像 / 视频（需额外下载 `mmproj` 文件，本脚本仅文本推理） |

### 下载模型

**方式一：Hugging Face CLI（推荐）**

```bash
# 安装 CLI（若尚未安装）
# curl -LsSf https://hf.co/cli/install.sh | bash

# 登录（部分仓库可能需要）
hf auth login

# 仅下载本配置使用的 Q4_K_M 量化文件
hf download HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive \
  --include "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf" \
  --local-dir I:\model\qwen3.6
```

**方式二：浏览器手动下载**

1. 打开 [模型文件页](https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/tree/main)
2. 下载 `Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf`
3. 放到 `I:\model\qwen3.6\` 目录（或修改启动脚本中的 `MODEL_FILE` 路径）

**其他量化版本（可选）**

同一仓库还提供 Q8_K_P（44 GB）、Q6_K_P（31 GB）、Q5_K_P（28 GB）、Q4_K_P（23 GB）、IQ4_XS（19 GB）等版本，可按显存与质量需求替换 `MODEL_FILE`。

---

## 环境要求

| 组件 | 要求 |
|------|------|
| **llama.cpp** | 需包含 `llama-server.exe`，默认路径 `I:\llama\` |
| **GPU** | NVIDIA CUDA 显卡（脚本针对 RTX 5070 Ti 16GB 调优） |
| **内存** | 建议 32GB 及以上 |
| **CPU** | 多核 CPU（测试环境：i7-14700F，28 线程） |
| **操作系统** | Windows（`.bat` 启动脚本） |

> **注意**：当前 llama.cpp 构建**不支持** `--dev CUDA0` 参数，GPU 由程序自动检测。脚本中已注明此限制。

---

## llama.cpp 安装

本项目的启动脚本依赖 **带 CUDA 支持的 `llama-server.exe`**，且需要较新版本以支持 MoE 的 `-ncmoe`、`--fit`、`-fitc` 等参数。以下提供两种安装方式。

### 方式一：下载预编译包（推荐）

适合大多数 Windows + NVIDIA 用户，无需自行编译。

1. 打开 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases)
2. 下载 **Windows CUDA** 预编译包，文件名类似：
   ```
   llama-<版本>-bin-win-cuda-12.4-x64.zip
   ```
3. 解压到固定目录，例如 `I:\llama\`
4. 确认目录中包含以下文件：
   ```
   llama-server.exe
   llama-cli.exe
   ggml-cuda.dll
   ```
5. 安装 **CUDA 12.x 运行时**（与预编译包版本匹配，如 12.4 / 12.6 / 12.8）
   - 下载：[NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
   - 驱动需支持对应 CUDA 版本（用 `nvidia-smi` 查看）

> **不要用 `winget install llama.cpp`**：该渠道常见为 CPU 或 Vulkan 构建，无法使用 NVIDIA GPU 加速。

#### CUDA DLL 缺失时的处理

若启动时报缺少 `cudart64_12.dll`、`cublas64_12.dll` 等，将以下文件从 CUDA 安装目录复制到 `llama-server.exe` 同级目录：

```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin\
  ├── cudart64_12.dll
  ├── cublas64_12.dll
  └── cublasLt64_12.dll
```

#### 验证 GPU 是否可用

```bat
cd /d I:\llama
llama-server.exe --list-devices
```

输出中应出现 `CUDA0`（你的 NVIDIA 显卡）。若只有 CPU，说明 CUDA 构建或运行时未正确加载。

### 方式二：从源码编译（进阶）

需要完整控制编译选项或预编译包不支持你的显卡架构时使用。

**依赖**

| 工具 | 说明 |
|------|------|
| [Visual Studio 2022](https://visualstudio.microsoft.com/) | 勾选「使用 C++ 的桌面开发」工作负载 |
| [CMake](https://cmake.org/download/) | 3.x 及以上 |
| [Git](https://git-scm.com/) | 克隆仓库 |
| [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads) | 与显卡驱动版本匹配 |

**编译步骤**

在 **「Developer PowerShell for VS 2022」** 或 **「x64 Native Tools Command Prompt」** 中执行：

```bat
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release -j
```

编译完成后，可执行文件位于：

```
llama.cpp\build\bin\Release\
  ├── llama-server.exe
  ├── llama-cli.exe
  └── ...
```

将整个 `Release` 目录内容复制到 `I:\llama\`，或修改启动脚本中的 `LLAMA_DIR` 指向该路径。

**常见编译问题**

| 问题 | 处理方式 |
|------|----------|
| `No CUDA toolset found` | 确认已安装 VS 2022（非 2019）且 CUDA Toolkit 路径正确 |
| 新显卡架构不支持 | 手动指定 `-DCMAKE_CUDA_ARCHITECTURES=120`（RTX 50 系 Blackwell 示例） |
| 缺少 CUDA DLL | 同方式一，复制运行时 DLL 到 exe 目录 |

更多细节见官方文档：[Building from Source](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

### 配置启动脚本路径

安装完成后，确认 `start_server.bat` 顶部路径与实际一致：

```bat
set "LLAMA_DIR=I:\llama"
set "MODEL_FILE=I:\model\qwen3.6\Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
```

---

## 目录结构

```
qwen_startup/                          # 本仓库
├── start_server.bat                   # 平衡模式：64K 上下文（推荐日常使用）
├── start_server_maxctx.bat            # 超长上下文模式：128K
└── README.md                          # 本文档

I:\llama\                              # llama.cpp（需自行安装）
├── llama-server.exe
└── ggml-cuda.dll

I:\model\qwen3.6\                      # 模型目录（需自行下载）
└── Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf
```

---

## 快速启动

双击或在命令行中运行：

```bat
REM 推荐：日常编码、Agent 对话（64K 上下文，约 47 t/s）
start_server.bat

REM 长文档、整库代码分析（128K 上下文，约 44 t/s，加载更慢）
start_server_maxctx.bat
```

启动成功后，服务地址为：

```
http://127.0.0.1:8080
```

OpenAI 兼容 API：

```
http://127.0.0.1:8080/v1
```

按 `Ctrl+C` 停止服务。

---

## 两份启动脚本的区别

两份脚本使用**同一模型文件**和**同一套采样参数**，差异在于内存分配策略与上下文规模，针对 **RTX 5070 Ti 16GB + 32GB RAM** 分别优化。

| 参数 | `start_server.bat`（平衡模式） | `start_server_maxctx.bat`（超长上下文） | 说明 |
|------|-------------------------------|----------------------------------------|------|
| **适用场景** | 日常编码、Agent 对话 | 长文档、整库代码分析 | — |
| **上下文 `-c`** | `65536`（64K） | `131072`（128K） | 最大 token 窗口 |
| **MoE CPU 层数 `-ncmoe`** | `18` | `20` | 更多层放 CPU → 释放显存给 KV，速度略降 |
| **GPU 推理余量 `-fitt`** | `1024` MB | `768` MB | `--fit` 为 GPU 保留的空闲显存 |
| **上下文下限 `-fitc`** | `8192` | `16384` | 防止 `--fit` 把上下文压得过低 |
| **Prompt Cache `-cram`** | `2048` MB | `1024` MB | 长上下文模式压缩 cache，避免与 KV 抢内存 |
| **上下文检查点 `-ctxcp`** | `32` | `16` | 检查点数量，影响长对话恢复与内存占用 |
| **预估速度** | ~47 t/s | ~44 t/s | 短文本差异不大，长 prefill 时 128K 更慢 |
| **OOM 风险** | 较低 | 较高 | 128K 失败时可改用 64K 或把 `-c` 改为 `98304` |

### 如何选择

- **默认用 `start_server.bat`**：速度与稳定性更好，64K 已覆盖绝大多数场景。
- **需要分析超长代码库或文档时用 `start_server_maxctx.bat`**：用更多 CPU 卸载和更小 prompt cache 换取 128K 上下文。
- **128K 启动失败（OOM）**：回退到 `start_server.bat`，或将 maxctx 脚本中的 `-c 131072` 改为 `-c 98304`（96K）。

---

## 内存分配原理

在 16GB 显存 + 32GB 内存的混合部署下，llama.cpp 通过 `-ncmoe` 将部分 MoE 层留在 CPU，其余权重与 KV 缓存优先使用 GPU；放不下的 KV 自动卸载到系统内存。

```
16GB 显存（平衡模式 ncmoe=18）:
  ├─ MoE 权重（GPU 部分）     ~11 GB
  ├─ KV Cache（GPU 部分）     ~3–4 GB   （64K × q4_0）
  └─ 推理余量（fitt）         ~1 GB

32GB 系统内存:
  ├─ MoE 权重（CPU 部分）     ~10 GB   （ncmoe 18 对应的卸载层）
  ├─ KV Cache（卸载部分）     ~4–8 GB  （超出 GPU 容量的 KV）
  ├─ Prompt Cache（cram）     ~2 GB
  └─ 系统与其他应用           ~8 GB
```

128K 模式下 `-ncmoe 20` 会把更多 MoE 层放到 CPU，`-cram 1024` 进一步压缩 prompt cache，为更大的 KV 腾出空间。

### ncmoe 速度参考（32K 短文本测试）

| ncmoe | eval t/s | 显存占用 | 内存占用 |
|-------|----------|----------|----------|
| 12 | 1.7 | ~15 GB | ~6 GB |
| 14 | 40 | ~15 GB | ~7 GB |
| 16 | 51 | ~13 GB | ~8 GB |
| **18** | **47** | **~11 GB** | **~10 GB** |
| **20** | **44** | **~11 GB** | **~10 GB** |

`ncmoe` 过小会导致显存不足；过大则 CPU 计算成为瓶颈。当前配置在 64K/128K 上下文与速度之间做了折中。

---

## 启动参数详解

以下为两份脚本共用的完整命令行（以平衡模式为例）：

```bat
llama-server.exe ^
  -m "%MODEL_FILE%" ^
  --host 127.0.0.1 --port 8080 ^
  --fit on -fitt 1024 -fitc 8192 ^
  -fa on ^
  -ncmoe 18 ^
  --no-mmap ^
  -c 65536 -np 1 -ctxcp 32 ^
  -ctk q4_0 -ctv q4_0 ^
  -cram 2048 ^
  --ui-mcp-proxy ^
  --reasoning off ^
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --presence-penalty 0.0 --repeat-penalty 1.0
```

### 路径与服务

| 参数 | 值 | 用途 |
|------|-----|------|
| `-m` | 模型 `.gguf` 路径 | 指定加载的量化模型文件 |
| `--host` | `127.0.0.1` | 监听地址（仅本机访问） |
| `--port` | `8080` | HTTP 服务端口 |

### 显存 / 内存自动适配（核心）

| 参数 | 值 | 用途 |
|------|-----|------|
| `--fit on` | 开启 | 根据设备显存自动调整层分配与上下文，避免 OOM |
| `-fitt` | `1024` / `768` | Fit 时为 GPU 保留的推理余量（MiB） |
| `-fitc` | `8192` / `16384` | Fit 时上下文 token 的下限，防止被压得太小 |
| `-ncmoe` | `18` / `20` | **MoE 模型专用**：末尾 N 层 MoE 放在 CPU，其余在 GPU；是实现「部分显存 + 部分内存」的关键参数 |
| `--no-mmap` | — | 禁用内存映射，权重完整读入 RAM/VRAM，混合卸载时更稳定 |

### 上下文与 KV 缓存

| 参数 | 值 | 用途 |
|------|-----|------|
| `-c` | `65536` / `131072` | 最大上下文长度（tokens） |
| `-np` | `1` | 并行 slot 数（单用户推理设为 1） |
| `-ctk` / `-ctv` | `q4_0` | KV Cache 中 Key / Value 的量化类型；`q4_0` 比 `q8_0` 省约一半显存，质量损失很小 |
| `-ctxcp` | `32` / `16` | 上下文检查点数量，用于长对话状态保存 |
| `-cram` | `2048` / `1024` | Prompt Cache 内存上限（MiB）；与 KV 共享系统内存，过大易 OOM |

### 性能优化

| 参数 | 值 | 用途 |
|------|-----|------|
| `-fa on` | 开启 | Flash Attention，降低注意力计算的显存与延迟 |

### 功能开关

| 参数 | 值 | 用途 |
|------|-----|------|
| `--ui-mcp-proxy` | — | 在 Web UI 中启用 MCP 代理 |
| `--reasoning off` | — | 关闭推理/思考链模式，直接输出最终回答（适合 Agent 与编码场景） |

### 默认采样参数

脚本采用 Qwen 官方推荐的**编码 / 精确任务**采样配置（非 thinking 模式）：

| 参数 | 值 | 用途 |
|------|-----|------|
| `--temp` | `0.6` | 温度，越低输出越稳定 |
| `--top-p` | `0.95` | 核采样概率阈值 |
| `--top-k` | `20` | 每步只从概率最高的 K 个 token 中采样 |
| `--min-p` | `0.0` | 最小概率过滤（关闭） |
| `--presence-penalty` | `0.0` | 存在惩罚，抑制重复话题 |
| `--repeat-penalty` | `1.0` | 重复惩罚（1.0 表示不额外惩罚） |

---

## 接入客户端

### OpenAI 兼容 API

任意支持 OpenAI API 的客户端均可接入：

```
API Base URL : http://127.0.0.1:8080/v1
Model        : （留空或填任意名称）
API Key      : （随意填写，本地服务不校验）
```

### Cursor / LC Code 等 Agent 编辑器

在 Agent / LLM 设置中填入上述 Base URL 即可。

### curl 测试

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}"
```

### Web UI

浏览器访问 `http://127.0.0.1:8080` 可使用 llama.cpp 内置聊天界面。

---

## 自定义调优

修改 `start_server.bat` 或 `start_server_maxctx.bat` 中的参数即可，无需改 llama.cpp 本体。

### 追求更快速度（牺牲上下文）

```bat
-ncmoe 16
-c 32768
-ctk q8_0 -ctv q8_0
```

### 追求更大上下文（牺牲速度）

```bat
-ncmoe 20
-c 131072
-cram 1024
```

→ 可直接使用 `start_server_maxctx.bat`。

### 修改路径

编辑脚本顶部的环境变量：

```bat
set "LLAMA_DIR=I:\llama"
set "MODEL_FILE=I:\model\qwen3.6\Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
set "HOST=127.0.0.1"
set "PORT=8080"
```

---

## 常见问题

**Q: 128K 启动失败或 OOM？**  
A: 使用 `start_server.bat`（64K）。若仍不够，将 maxctx 脚本的 `-c 131072` 改为 `-c 98304`。

**Q: 比 32K 配置慢了很多？**  
A: 64K/128K 主要在长上下文 **prefill** 阶段变慢；日常短对话速度接近。若只在乎速度，可用 `ncmoe 16` + `-c 32768`。

**Q: 能否达到模型原生 262K 上下文？**  
A: 32GB 内存不足。需要 64GB+ 内存或更大显存显卡。

**Q: 是否需要 `--jinja`？**  
A: 模型卡建议使用 `--jinja` 以正确应用聊天模板。当前 `llama-server` 已内置 chat template 支持；若对话格式异常，可在命令行末尾追加 `--jinja` 测试。

**Q: 如何启用视觉（图像 / 视频）？**  
A: 需额外下载 `mmproj-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf`（约 899 MB），并在启动时加入 `--mmproj` 参数。本脚本仅配置文本推理。

**Q: 加载时间很长？**  
A: 128K 模式首次加载需分配大量 KV 与检查点内存，属正常现象。`--no-mmap` 也会使启动比 mmap 模式稍慢，但混合卸载更稳定。

---

## 参考链接

- 模型仓库：[HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive](https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive)
- 基础模型：[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- llama.cpp Fit 机制：[PR #16391](https://github.com/ggml-org/llama.cpp/pull/16391)
- GGUF 格式说明：[Hugging Face GGUF 文档](https://huggingface.co/docs/hub/gguf)
