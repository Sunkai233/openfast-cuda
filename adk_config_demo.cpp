// adk_config_demo.cpp — ADK 扩展配置读取器: 解析模块输入文件末尾的可选 ADK 块 → g_adk。
// 规则: 有 ADK_* 关键字就启用对应新功能; 没有就保持默认(=原版行为, 逐位一致)。
#include <cstdio>
#include <cstring>
enum {ADK_CPU,ADK_GPU};   enum {ADK_DOUBLE,ADK_FLOAT};   enum {ADK_THREAD,ADK_BLOCK};
struct ADK_Config { int backend, precision, diff, gpu_reduce; };
static ADK_Config g_adk;

static void adk_reset(){ g_adk = {ADK_CPU, ADK_DOUBLE, 0, ADK_THREAD}; }   // 默认 = 原版行为

// 解析一行 "VALUE  ADK_Keyword  - comment"; 命中则更新 g_adk
static void adk_parse_line(const char* line){
   char val[64], key[96];
   if(sscanf(line, "%63s %95s", val, key) != 2) return;
   if(strncmp(key,"ADK_",4) != 0) return;                       // 只认 ADK_* 字段, 标准字段一律跳过
   if(strstr(key,"ADK_Backend"))        g_adk.backend    = strstr(val,"GPU")  ? ADK_GPU   : ADK_CPU;
   else if(strstr(key,"ADK_Precision")) g_adk.precision  = strstr(val,"FLOAT")? ADK_FLOAT : ADK_DOUBLE;
   else if(strstr(key,"ADK_Diff"))      g_adk.diff       = (!strcmp(val,"True")||!strcmp(val,"TRUE")) ? 1 : 0;
   else if(strstr(key,"ADK_GPUReduce")) g_adk.gpu_reduce = strstr(val,"BLOCK")? ADK_BLOCK : ADK_THREAD;
}
// 读模块输入文件: 逐行扫描, 标准字段被跳过, 只有 ADK_* 行生效。文件不存在 → 默认。
static void adk_read_config(const char* fname){
   adk_reset();
   FILE* f = fopen(fname,"r"); if(!f) return;
   char line[512];
   while(fgets(line,sizeof(line),f)) adk_parse_line(line);
   fclose(f);
}
static void show(const char* tag){
   printf("  %-22s backend=%-3s precision=%-6s diff=%-5s reduce=%s\n", tag,
     g_adk.backend?"GPU":"CPU", g_adk.precision?"FLOAT":"DOUBLE",
     g_adk.diff?"True":"False", g_adk.gpu_reduce?"BLOCK":"THREAD");
}
int main(){
   printf("===== ADK 扩展配置读取器(向后兼容入口) =====\n");
   // 写两个临时模块输入文件: 一个无 ADK 块(标准), 一个有 ADK 块
   FILE* a=fopen("/tmp/ad_noblock.dat","w");
   fprintf(a,"          2   DBEMT_Mod  - ...\n          4   UA_Mod     - ...\n"); fclose(a);
   FILE* b=fopen("/tmp/ad_block.dat","w");
   fprintf(b,"          2   DBEMT_Mod  - ...\n          4   UA_Mod     - ...\n");
   fprintf(b,"======  ADK EXTENSIONS (optional)  ======\n");
   fprintf(b,"GPU          ADK_Backend     - backend {CPU,GPU}\n");
   fprintf(b,"FLOAT        ADK_Precision   - {DOUBLE,FLOAT}\n");
   fprintf(b,"True         ADK_Diff        - differentiable\n");
   fprintf(b,"BLOCK        ADK_GPUReduce   - {THREAD,BLOCK}\n"); fclose(b);

   adk_read_config("/tmp/ad_noblock.dat"); show("无ADK块(标准算例):");
   adk_read_config("/tmp/ad_block.dat");   show("有ADK块(启用新功能):");
   adk_read_config("/tmp/does_not_exist"); show("文件不存在(默认):");
   printf("\n→ 标准算例(无块) → 全默认(CPU/DOUBLE/原版逐位一致); 加块 → 按需启用 GPU/FLOAT/可微/BLOCK\n");
   printf("→ 这就是新功能的输入入口: 改一份算例的对应.dat末尾, 不动任何标准字段, 原版照样能读\n");
   return 0;
}
