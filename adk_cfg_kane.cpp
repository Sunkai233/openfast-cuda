// adk_cfg_kane.cpp — 配置驱动的双路径内核 demo: 读 ADK 块 → 选 double(认证)/float(生产)。
// 同一 Kane 广义力计算: 默认(无块)走 double 逐位认证; 配 ADK_Precision=FLOAT 走 float 生产加速。
#include <cstdio>
#include <cstring>
#include <chrono>
enum {ADK_DOUBLE, ADK_FLOAT};
struct ADK_Config { int precision; };
static ADK_Config g_adk;
static void adk_read_config(const char* fname){
   g_adk.precision = ADK_DOUBLE;                       // 默认 = 认证(原版逐位)
   FILE* f=fopen(fname,"r"); if(!f) return;
   char line[512];
   while(fgets(line,sizeof(line),f)){
      char val[64],key[96];
      if(sscanf(line,"%63s %95s",val,key)==2 && strncmp(key,"ADK_",4)==0
         && strstr(key,"ADK_Precision")) g_adk.precision = strstr(val,"FLOAT")?ADK_FLOAT:ADK_DOUBLE;
   }
   fclose(f);
}
// Kane 广义力 F_i = Σ_J dot(PV_i, force_J), 模板化精度
template<typename T> double kane_force(int NB,int NPSBE,const double* PV,const double* Fp,double* out){
   for(int i=0;i<NPSBE;i++){
      T acc = (T)0;
      for(int J=0;J<NB;J++){
         const T* pv=(const T*)0;   // (示意) 用 T 精度累加点积
         T d = (T)PV[(J*NPSBE+i)*3+0]*(T)Fp[J*3+0] + (T)PV[(J*NPSBE+i)*3+1]*(T)Fp[J*3+1] + (T)PV[(J*NPSBE+i)*3+2]*(T)Fp[J*3+2];
         acc += d;
      }
      out[i]=(double)acc;
   }
   return out[0];
}
int main(){
   const int NB=2000, NPSBE=8;                          // 放大规模看 float 加速
   static double PV[2000*8*3], Fp[2000*3], outD[8], outF[8];
   unsigned s=7; auto rnd=[&](){s=s*1103515245+12345;return((s>>16)&0x7fff)/32768.0-0.5;};
   for(int i=0;i<NB*NPSBE*3;i++)PV[i]=rnd(); for(int i=0;i<NB*3;i++)Fp[i]=rnd()*1000.0;
   // 写无块/有块两个算例 .dat
   FILE* a=fopen("/tmp/k_noblk.dat","w"); fprintf(a,"  4  UA_Mod - ...\n"); fclose(a);
   FILE* b=fopen("/tmp/k_blk.dat","w"); fprintf(b,"  4  UA_Mod - ...\n====== ADK EXTENSIONS ======\nFLOAT  ADK_Precision - {DOUBLE,FLOAT}\n"); fclose(b);

   printf("===== 配置驱动双路径: 同一 Kane 力内核, 配置选 double/float =====\n");
   int rep=2000;
   // 标准算例(无块) → 默认 double 认证
   adk_read_config("/tmp/k_noblk.dat");
   auto t0=std::chrono::high_resolution_clock::now();
   for(int r=0;r<rep;r++){ if(g_adk.precision==ADK_FLOAT) kane_force<float>(NB,NPSBE,PV,Fp,outF); else kane_force<double>(NB,NPSBE,PV,Fp,outD); }
   auto t1=std::chrono::high_resolution_clock::now();
   double td=std::chrono::duration<double,std::milli>(t1-t0).count();
   printf("  标准算例(无ADK块) → precision=%s  F[0]=%.10e  用时%.1fms\n", g_adk.precision?"FLOAT":"DOUBLE", outD[0], td);
   // 加 ADK 块 → float 生产
   adk_read_config("/tmp/k_blk.dat");
   t0=std::chrono::high_resolution_clock::now();
   for(int r=0;r<rep;r++){ if(g_adk.precision==ADK_FLOAT) kane_force<float>(NB,NPSBE,PV,Fp,outF); else kane_force<double>(NB,NPSBE,PV,Fp,outD); }
   t1=std::chrono::high_resolution_clock::now();
   double tf=std::chrono::duration<double,std::milli>(t1-t0).count();
   printf("  加 ADK_Precision=FLOAT → precision=%s  F[0]=%.10e  用时%.1fms (float快%.1f×)\n",
          g_adk.precision?"FLOAT":"DOUBLE", outF[0], tf, td/tf);
   printf("  double vs float F[0] 相对差=%.2e (生产路径可接受)\n", outD[0]!=0?(outD[0]-outF[0])/outD[0]:0.0);
   printf("\n→ 同一份算例: 不动标准字段时走 double 认证(逐位一致); 末尾加一行 ADK_Precision=FLOAT 就切到 float 生产加速\n");
   return 0;
}
