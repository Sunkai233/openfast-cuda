# ADK 计算配置接口

增加的所有内核（FVW 涡丝 / rVPM 粒子涡 / BEMT / UA / DBEMT / IAG 的 CPU/GPU 各路径）由一套统一开关驱动，**在输入时配置"怎么算"**，不改物理模型（物理模型仍由 OpenFAST 输入文件 Wake_Mod / RegFunction / UA_Mod 决定）。

## 配置来源（优先级从低到高）
1. 内置默认：`backend=GPU, gpu_reduce=thread, fmad=off`（默认即认证级 bit-identical）
2. 算例目录的 `adk.conf` 文件
3. 环境变量（覆盖上面两者）

## 配置项

| 项 | adk.conf 键 | 环境变量 | 取值 | 含义 |
|---|---|---|---|---|
| 后端 | `backend` | `ADK_BACKEND` | 0=CPU, 1=GPU | CPU 顺序（逐位等价 Fortran）/ GPU |
| GPU 归约 | `gpu_reduce` | `ADK_GPU_REDUCE` | 0=thread,1=block,2=kahan | thread=逐位认证 / block=最快(可能漂移) / kahan=最高精度并行 |
| FMA | `fmad` | `ADK_FMAD` | 0=关,1=开 | 关→纯算术模块逐位一致；开→快 |
| 正则化覆盖 | `reg_function` | `ADK_REG` | -1=用OpenFAST输入, 0..4 | None/Rankine/LambOseen/Vatistas/Offset |
| 打印配置 | `verbose` | `ADK_VERBOSE` | 0/1 | 启动时打印当前配置 |

## adk.conf 示例
```
backend = 1
gpu_reduce = 0
fmad = 0
verbose = 1
```

## 典型用法
- **认证/验证**（要逐位复现 Fortran）：`ADK_BACKEND=1 ADK_GPU_REDUCE=0`（GPU thread）或 `ADK_BACKEND=0`（CPU）
- **生产加速**（多机/大尾流）：`ADK_GPU_REDUCE=1`（GPU block，最快，长时序可周期 CPU 校正）
- **精度优先的并行**：`ADK_GPU_REDUCE=2`（Kahan）

## 选择依据（实测）
- 单机小算例：thread 欠占用慢、block 最快(163x)
- 多机/大算例：thread 既快(30机17x)又 bit-identical → 首选
- N² 类(FVW/rVPM) block-per-target 归约 ~258x；批量类(BEMT/UA/IAG) thread-per-case 72~319x
