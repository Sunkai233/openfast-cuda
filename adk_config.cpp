// adk_config.cpp — 编进 openfast 的全局 ADK 配置。openfast 启动时(constructor)读 ADK_AD_DAT 指向的模块输入文件,
// 解析末尾可选 ADK 块填 g_adk; 无文件/无块 → 全默认(=原版逐位一致)。各内核按 g_adk 选认证/生产路径。
#include <cstdio>
#include <cstdlib>
#include <cstring>
struct ADK_Config { int backend, precision, diff, gpu_reduce; };
ADK_Config g_adk = {0,0,0,0};   // 默认: CPU / DOUBLE / 不可微 / THREAD(逐位认证)

extern "C" void adk_read_config(const char* fname){
   g_adk = {0,0,0,0};
   FILE* f=fopen(fname,"r"); if(!f) return;
   char line[512];
   while(fgets(line,sizeof(line),f)){
      char val[64], key[96];
      if(sscanf(line,"%63s %95s",val,key)==2 && strncmp(key,"ADK_",4)==0){
         if(strstr(key,"ADK_Backend"))        g_adk.backend    = strstr(val,"GPU")  ? 1:0;
         else if(strstr(key,"ADK_Precision")) g_adk.precision  = strstr(val,"FLOAT")? 1:0;
         else if(strstr(key,"ADK_Diff"))      g_adk.diff       = (!strcmp(val,"True")||!strcmp(val,"TRUE"))?1:0;
         else if(strstr(key,"ADK_GPUReduce")) g_adk.gpu_reduce = strstr(val,"BLOCK")? 1:0;
      }
   }
   fclose(f);
}
// openfast 启动时自动执行: 读 ADK_AD_DAT 指定文件并播报配置(证明端到端读到 .dat 末尾 ADK 块)
__attribute__((constructor)) static void adk_startup(){
   const char* fn = getenv("ADK_AD_DAT");
   if(!fn) return;
   adk_read_config(fn);
   fprintf(stderr, "[ADK] read %s -> backend=%s precision=%s diff=%s reduce=%s\n", fn,
      g_adk.backend?"GPU":"CPU", g_adk.precision?"FLOAT":"DOUBLE",
      g_adk.diff?"True":"False", g_adk.gpu_reduce?"BLOCK":"THREAD");
}
