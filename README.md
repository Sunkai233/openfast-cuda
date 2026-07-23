# OpenFAST-CUDA (ADK):OpenFAST 计算模块的 CUDA/C++ 高性能重实现

本项目把 [OpenFAST](https://github.com/OpenFAST/openfast) 的主要计算模块用 CUDA/C++
重新实现，以获得 GPU 加速，同时保持与原始 Fortran 参考实现的数值一致性。所有新增内核由
一套统一的配置接口驱动（详见 [`ADK_CONFIG.md`](ADK_CONFIG.md)），在输入阶段配置"怎么算"，
而不改变物理模型本身（物理模型仍由 OpenFAST 输入文件的 `Wake_Mod` / `RegFunction` /
`UA_Mod` 等决定）。

## 统一配置接口（三档精度/性能）

计算路径由 `adk.conf` 文件或环境变量统一切换，提供三档归约策略：

- **bit-identical 认证**（`ADK_GPU_REDUCE=0`，GPU thread 归约）：GPU 线程按顺序归约，
  逐位复现 Fortran 结果，用于认证/验证。CPU 顺序后端（`ADK_BACKEND=0`）同样逐位等价。
- **最快 block 归约**（`ADK_GPU_REDUCE=1`，GPU block 归约）：并行块归约，速度最快
  （小算例可能有浮点漂移，长时序可周期性 CPU 校正）。
- **Kahan 高精度**（`ADK_GPU_REDUCE=2`）：Kahan 补偿求和，精度优先的并行路径。

配置来源优先级从低到高：内置默认（`backend=GPU, gpu_reduce=thread, fmad=off`，默认即
认证级 bit-identical）→ 算例目录的 `adk.conf` → 环境变量。完整配置项见
[`ADK_CONFIG.md`](ADK_CONFIG.md)。

## 覆盖的模块

从文件命名归纳，已重实现的 OpenFAST 计算模块包括：

- **BeamDyn**（几何精确梁理论）：`adk_bd_*`
- **ElastoDyn**（结构动力学，Kane 方程/形函数/铰接）：`adk_ed_*`、`adk_elemk_beam`、`adk_cfg_kane`
- **AeroDisk**（气动盘载荷）：`adk_aerodisk_loads`
- **AWAE**（尾流合并 / Ambient Wind & Array Effects）：`adk_awae_mergewake`
- **FEAM**（有限元系泊）与 **MoorDyn** 张力/悬链线：`adk_feam_elemmat`、`adk_md_tension`、`adk_catenary`
- **Morison**（水动力：拖曳/惯性/几何）：`adk_morison_*`
- **SeaState / 波浪**：`adk_seastate`、`adk_wavenumber`、`adk_ocean_gpu`
- **LinDyn**（线性状态空间）：`adk_lindyn_statespace`
- **SED**（Simplified ElastoDyn，简化转子动力学）：`adk_sed_rotordyn`
- **ExtPtfm**（外部平台缩聚）：`adk_extptfm_condense`
- **TurbSim**（IEC 湍流谱）：`adk_turbsim_iecspec`、`adk_uniform_getvel`
- **ROSCO**（风机控制器与整定）：`adk_rosco_*`、`adk_discon`
- **FVW**（涡丝自由涡尾流）与 **rVPM**（正则化粒子涡方法）：`adk_fvw_gpu`、`fvw_*`、`rvpm_*`
- **SOWFA**（LES / PISO 流场求解器、多重网格、致动线）：`adk_sowfa_*`
- **尾流偏转 / wake steering**（含梯度）：`adk_wakesteer_*`、`adk_cvp*`
- **MPC**（模型预测控制）：`adk_mpc*`
- **风速估计**（WSE-EKF，扩展卡尔曼滤波）：`adk_wse_ekf`
- **BEMT / UA / IAG** 批量气动内核、耦合 FSI 求解与冰载荷等：`adk_farm_bemt`、`adk_coupled_*`、`adk_iceforce` 等

## 实测加速比

在参考硬件上相对 Fortran 参考实现的实测加速比范围约 **17~319 倍**：

- **N² 类**（FVW 涡丝 / rVPM 粒子涡）：block-per-target 归约约 **258x**
- **批量类**（BEMT / UA / IAG）：thread-per-case 路径 **72~319x**
- **30 机大算例**：GPU thread 归约仍达 **17x**，且 **bit-identical**（逐位复现 Fortran）

选择依据（实测）：单机小算例 thread 归约欠占用偏慢、block 归约最快；多机/大算例 thread
归约既快又 bit-identical，是首选。更多细节见 [`ADK_CONFIG.md`](ADK_CONFIG.md)。

## 验证测试

仓库中的 `*_test.f90` 文件是对照 Fortran 参考实现的验证测试，用于确认 CUDA/C++ 重实现在
各归约档位下的数值一致性。

> 说明：NREL OpenFAST 的原始 Fortran 参考代码（`_ref_*.f90`）与内部开发脚本未包含在本仓库中。
> 若需复现对照验证，请自备 [OpenFAST 源码](https://github.com/OpenFAST/openfast)。

## License

本项目采用 **Apache License 2.0**（见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)）。

本项目衍生自 NREL 开发的 OpenFAST（同为 Apache-2.0 许可）。OpenFAST 原始版权归
OpenFAST authors / U.S. National Renewable Energy Laboratory (NREL) 所有。
