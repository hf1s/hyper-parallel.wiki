# Hyper 任务启动说明

核对日期：2026-09-23。以下是当前公共 loss 收敛版本的十步精度验证任务；已实际连接服务器确认脚本、配置和数据文件存在。本次仅整理说明，没有启动训练；本版十步 NPU 精度回归仍待完成。

## 1. 服务器地址

| 项目 | 内容 |
| --- | --- |
| 服务器 IP | `8.92.7.129` |
| SSH 端口 | `22` |
| 登录用户 | `dz` |
| 本机 SSH 别名 | `lanqu-dev-129` |
| 服务器主机名 | `ascend129` |
| 运行容器 | `cann850-dev3` |

在已配置密钥的这台 Mac 上登录，再进入容器：

```bash
ssh -o BatchMode=yes lanqu-dev-129
docker exec -it cann850-dev3 bash
```

**下文 `/workspace/...` 均是容器内路径。**

## 2. 拉起 Hyper 的脚本

启动脚本：

```text
/workspace/jt-native-loss/evidence/run-validation.sh
```

进入容器后执行：

```bash
bash /workspace/jt-native-loss/evidence/run-validation.sh
```

也可以直接从 Mac 发起（前台运行）：

```bash
ssh -o BatchMode=yes lanqu-dev-129 \
  'docker exec cann850-dev3 bash /workspace/jt-native-loss/evidence/run-validation.sh'
```

任务使用 8 张 NPU。启动前在服务器执行 `npu-smi info` 确认卡空闲；如果有其他任务占卡，等待其完成。同一任务不要重复启动。

### 脚本使用的代码、配置和入口

| 项目 | 容器内路径 / 设置 |
| --- | --- |
| Hyper 代码目录 | `/workspace/jt-native-loss/hyper-parallel` |
| Python 环境 | `/workspace/jt-native-loss/.venv/bin/python` |
| 验证入口 | `/workspace/jt-native-loss/evidence/verify_ten.py` |
| Hyper 运行 YAML | `/workspace/jt-native-loss/hyper-parallel/hyper_parallel/models/jt_deepseek_v3/recipes/jt_deepseek_v3.yaml` |
| 模型参考配置 | `/workspace/hf-ten-step/reference/reference.yaml` |
| 导出的初始权重目录 | `/workspace/alignment-v1/reference-run` |
| 输入一致性核对文件 | `/workspace/jt-layout-review/data-loss-review/archive/expected_inputs.npz` |
| 训练设置 | 10 步；序列长度 262144（256K）；TP8、EP8、DP1、CP1、PP1；开启 sequence parallel；global/micro batch size 均为 1 |

`verify_ten.py` 调用公共 `TextTrainer.train()`，同时记录 loss、梯度范数、分项指标，核对实际训练输入，并保存第 1、10 步权重。它是本次精度验证的观测入口。

脚本会加载 Ascend 环境和 `/workspace/hccl-shared.sh`，再用 `torch.distributed.run` 启动 8 个进程（端口 `29839`）。YAML 中的参考配置、初始权重、数据前缀占位值，由启动脚本通过命令行覆盖；不要直接使用未覆盖路径的 YAML 启动。

日志位置：

```text
/workspace/jt-native-loss/evidence/initial/ten.log
```

训练开始后，在另一个终端查看：

```bash
ssh -o BatchMode=yes lanqu-dev-129 \
  'docker exec cann850-dev3 tail -f /workspace/jt-native-loss/evidence/initial/ten.log'
```

各 rank 的 JSON 和第 1、10 步权重也写入同一 `initial/` 目录。现有脚本固定使用此输出目录，重复运行会覆盖同名证据文件；需要保留旧结果时先另行归档。

## 3. Hyper 使用的数据集路径

数据目录：

```text
/workspace/jt-layout-review/data-loss-review/data
```

**传给 `dataset.data_path` 的是以下前缀，不是目录，也不带 `.bin` 或 `.idx` 后缀：**

```text
/workspace/jt-layout-review/data-loss-review/data/alignment
```

对应 6 个文件：

```text
alignment.tokens.bin
alignment.tokens.idx
alignment.labels.bin
alignment.labels.idx
alignment.loss_mask.bin
alignment.loss_mask.idx
```

这是当前精度对齐的 10 条完整 256K 样本，通过公共 `IndexedSupervisedDataset` 读取。token、已移位 label 和 loss mask 分别保存为三组 Indexed `.bin/.idx` 文件；不重新分词或重新采样，保留两边对齐所需的监督信息。

`expected_inputs.npz` 仅用于核对读取结果，实际训练数据来自上述六个 `.bin/.idx` 文件。

服务器：8.92.7.129:22，容器 cann850-dev3。
启动脚本（容器内）：bash /workspace/jt-native-loss/evidence/run-validation.sh

数据集前缀（容器内）：/workspace/jt-layout-review/data-loss-review/data/alignment
