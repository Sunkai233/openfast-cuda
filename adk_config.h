/* adk_config.h — ADK 统一计算配置接口:输入时配置"怎么算"(后端/并行模式/精度/正则化)
 * 配置来源(优先级从低到高):内置默认 → 算例目录的 adk.conf 文件 → 环境变量
 * 让所有增加的内核(FVW/rVPM/BEMT/UA/IAG 的 CPU/GPU 各路径)由同一套开关驱动。 */
#ifndef ADK_CONFIG_H
#define ADK_CONFIG_H
#ifdef __cplusplus
extern "C" {
#endif
/* 后端 */
#define ADK_CPU 0
#define ADK_GPU 1
/* GPU 归约/并行模式 */
#define ADK_REDUCE_THREAD 0   /* thread-per-target,累加顺序匹配 Fortran → bit-identical(认证) */
#define ADK_REDUCE_BLOCK  1   /* block-per-target + 树归约,最快(生产),归约顺序差 1e-14 会混沌漂移 */
#define ADK_REDUCE_KAHAN  2   /* block + Kahan 补偿(精度最高的并行,仍非 bit-identical) */
typedef struct {
    int backend;       /* ADK_CPU / ADK_GPU */
    int gpu_reduce;    /* ADK_REDUCE_THREAD / BLOCK / KAHAN */
    int fmad;          /* 0=关FMA(纯算术模块逐位一致) 1=开FMA(快) */
    int reg_function;  /* FVW/rVPM 正则化覆盖: -1=用OpenFAST输入, 0..4=None/Rankine/LambOseen/Vatistas/Offset */
    int verbose;       /* 1=启动打印当前配置 */
} ADK_Config;
extern ADK_Config g_adk;
void adk_config_init(void);   /* 加载配置(幂等,首次调用时读 adk.conf + 环境变量) */
#ifdef __cplusplus
}
#endif
#endif
