// adk_fvw_gpu.cu — GPU 版 ui_seg(extern "C" adk_fvw_uiseg),集成进 OpenFAST 跑完整 OLAF 仿真。
// 持久显存(static,按需扩容)+ H2D/kernel/D2H。thread-per-CP(累加顺序匹配 Fortran),编译用 -fmad=false 关 FMA 逼近 bit-identical。
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include "adk_config.h"
#define PIc 3.14159265358979323846
// ===== ADK 统一配置(输入时配置"怎么算")=====
ADK_Config g_adk = {ADK_GPU, ADK_REDUCE_THREAD, 0, -1, 0}; // 默认: GPU + thread(bit-identical)
static int adk_inited=0;
static int adk_geti(const char*n,int d){ const char*e=getenv(n); return e?atoi(e):d; }
extern "C" void adk_config_init(void){
    if(adk_inited) return; adk_inited=1;
    FILE*f=fopen("adk.conf","r");
    if(f){ char k[64],eq[8]; int v; while(fscanf(f," %63[^= ] %7[=] %d",k,eq,&v)==3){
        if(!strcmp(k,"backend"))g_adk.backend=v; else if(!strcmp(k,"gpu_reduce"))g_adk.gpu_reduce=v;
        else if(!strcmp(k,"fmad"))g_adk.fmad=v; else if(!strcmp(k,"reg_function"))g_adk.reg_function=v;
        else if(!strcmp(k,"verbose"))g_adk.verbose=v; } fclose(f); }
    g_adk.backend=adk_geti("ADK_BACKEND",g_adk.backend); g_adk.gpu_reduce=adk_geti("ADK_GPU_REDUCE",g_adk.gpu_reduce);
    g_adk.fmad=adk_geti("ADK_FMAD",g_adk.fmad); g_adk.reg_function=adk_geti("ADK_REG",g_adk.reg_function); g_adk.verbose=adk_geti("ADK_VERBOSE",g_adk.verbose);
    if(g_adk.verbose) fprintf(stderr,"[ADK config] backend=%s gpu_reduce=%d(0thread/1block/2kahan) fmad=%d reg=%d\n",g_adk.backend?"GPU":"CPU",g_adk.gpu_reduce,g_adk.fmad,g_adk.reg_function);
}
// CPU 顺序实现(backend=CPU 时,逐位等价 Fortran ui_seg)
static void cpu_uiseg(int cs,int ce,const double*CPs,int ss,int se,const double*SP,const int*SC,const double*SG,int Reg,const double*RP,double*Uind){
    const double PREC=2.220446049250313e-16/100.0,MINDENOM=0.0,MIN_EXP=-10.0,fpi=0.25/PIc;
    for(int icp=cs;icp<=ce;icp++){ const double*CP=&CPs[(icp-1)*3]; double ux=0,uy=0,uz=0;
        for(int is=ss;is<=se;is++){ int p1=SC[(is-1)*4],p2=SC[(is-1)*4+1]; const double*P1=&SP[(p1-1)*3],*P2=&SP[(p2-1)*3];
            double xa=CP[0]-P1[0],ya=CP[1]-P1[1],za=CP[2]-P1[2],xb=CP[0]-P2[0],yb=CP[1]-P2[1],zb=CP[2]-P2[2];
            double na=sqrt(xa*xa+ya*ya+za*za),nb=sqrt(xb*xb+yb*yb+zb*zb),den=na*nb*(na*nb+xa*xb+ya*yb+za*zb);
            if(den>PREC){ double cx=ya*zb-za*yb,cy=za*xb-xa*zb,cz=xa*yb-ya*xb,no=cx*cx+cy*cy+cz*cz;
                if(no>PREC){ double r0=(xa-xb)*(xa-xb)+(ya-yb)*(ya-yb)+(za-zb)*(za-zb);
                    if(r0>PREC){ double G=SG[is-1],Kv;
                        if(Reg==0)Kv=G*fpi*(na+nb)/(den+MINDENOM); else if(Reg==4)Kv=G*fpi*(na+nb)/(den+RP[is-1]*RP[is-1]*r0+MINDENOM);
                        else{ double rb=(no/r0)/(RP[is-1]*RP[is-1]),Kr; if(Reg==1)Kr=(rb<1.0)?rb:1.0; else if(Reg==2){double ev=-1.25643*rb;Kr=(ev<MIN_EXP)?1.0:1.0-exp(ev);} else Kr=rb/sqrt(1.0+rb*rb); Kv=G*fpi*Kr*(na+nb)/(den+MINDENOM); }
                        ux+=Kv*cx;uy+=Kv*cy;uz+=Kv*cz; } } }
        }
        Uind[(icp-1)*3]+=ux;Uind[(icp-1)*3+1]+=uy;Uind[(icp-1)*3+2]+=uz;
    }
}
// profiling
static double g_th2d=0,g_tk=0,g_td2h=0; static long g_ncall=0; static double g_totN2=0;
static void adk_fvw_report(){ if(g_ncall>0)
    fprintf(stderr,"[ADK FVW GPU profile] calls=%ld  H2D=%.1fms kernel=%.1fms D2H=%.1fms total=%.1fms  累计N^2=%.2e\n",
        g_ncall,g_th2d,g_tk,g_td2h,g_th2d+g_tk+g_td2h,g_totN2); }
static bool g_reg=false;

__device__ inline void seg_uind(double c0,double c1,double c2,const double*P1,const double*P2,
    double G,int Reg,double rp,double&ux,double&uy,double&uz){
    const double PREC=2.220446049250313e-16/100.0,MINDENOM=0.0,MIN_EXP=-10.0,fpi=0.25/PIc;
    double xa=c0-P1[0],ya=c1-P1[1],za=c2-P1[2], xb=c0-P2[0],yb=c1-P2[1],zb=c2-P2[2];
    double na=sqrt(xa*xa+ya*ya+za*za),nb=sqrt(xb*xb+yb*yb+zb*zb);
    double den=na*nb*(na*nb+xa*xb+ya*yb+za*zb);
    if(den>PREC){ double cx=ya*zb-za*yb,cy=za*xb-xa*zb,cz=xa*yb-ya*xb; double no=cx*cx+cy*cy+cz*cz;
        if(no>PREC){ double r0=(xa-xb)*(xa-xb)+(ya-yb)*(ya-yb)+(za-zb)*(za-zb);
            if(r0>PREC){ double Kv;
                if(Reg==0) Kv=G*fpi*(na+nb)/(den+MINDENOM);
                else if(Reg==4) Kv=G*fpi*(na+nb)/(den+rp*rp*r0+MINDENOM);
                else{ double rb=(no/r0)/(rp*rp),Kr;
                    if(Reg==1) Kr=(rb<1.0)?rb:1.0;
                    else if(Reg==2){ double ev=-1.25643*rb; Kr=(ev<MIN_EXP)?1.0:1.0-exp(ev); }
                    else Kr=rb/sqrt(1.0+rb*rb);
                    Kv=G*fpi*Kr*(na+nb)/(den+MINDENOM); }
                ux+=Kv*cx; uy+=Kv*cy; uz+=Kv*cz; } } }
}
// thread-per-CP:每线程一个 CP,顺序累加段(= Fortran 顺序),Uind 累加(+=,匹配 ui_seg side-effect)
__global__ void k_thread(int cs,int ce,const double*CPs,int ss,int se,const double*SP,const int*SC,const double*SG,int Reg,const double*RP,double*U){
    int icp=blockIdx.x*blockDim.x+threadIdx.x+cs; if(icp>ce)return; const double*CP=&CPs[(icp-1)*3];
    double ux=0,uy=0,uz=0;
    for(int is=ss;is<=se;is++) seg_uind(CP[0],CP[1],CP[2],&SP[(SC[(is-1)*4]-1)*3],&SP[(SC[(is-1)*4+1]-1)*3],SG[is-1],Reg,RP[is-1],ux,uy,uz);
    U[(icp-1)*3]+=ux; U[(icp-1)*3+1]+=uy; U[(icp-1)*3+2]+=uz;
}
// block-per-CP:每 block 一个 CP + 段归约(快,但归约顺序 != Fortran)。环境变量 ADK_FVW_GPU_BLOCK=1 启用
__global__ void k_block(int cs,int ce,const double*CPs,int ss,int se,const double*SP,const int*SC,const double*SG,int Reg,const double*RP,double*U){
    int icp=blockIdx.x+cs; if(icp>ce)return; int tid=threadIdx.x; const double*CP=&CPs[(icp-1)*3];
    double ux=0,uy=0,uz=0;
    for(int is=ss+tid;is<=se;is+=blockDim.x) seg_uind(CP[0],CP[1],CP[2],&SP[(SC[(is-1)*4]-1)*3],&SP[(SC[(is-1)*4+1]-1)*3],SG[is-1],Reg,RP[is-1],ux,uy,uz);
    __shared__ double su[256],sv[256],sw[256]; su[tid]=ux;sv[tid]=uy;sw[tid]=uz; __syncthreads();
    for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s){su[tid]+=su[tid+s];sv[tid]+=sv[tid+s];sw[tid]+=sw[tid+s];} __syncthreads(); }
    if(tid==0){ U[(icp-1)*3]+=su[0];U[(icp-1)*3+1]+=sv[0];U[(icp-1)*3+2]+=sw[0]; }
}
// block-per-CP + Kahan 补偿求和:线程内 Kahan 累加 + 树归约带补偿,把归约浮点误差降到机器精度逼近顺序和
__global__ void k_kahan(int cs,int ce,const double*CPs,int ss,int se,const double*SP,const int*SC,const double*SG,int Reg,const double*RP,double*U){
    int icp=blockIdx.x+cs; if(icp>ce)return; int tid=threadIdx.x; const double*CP=&CPs[(icp-1)*3];
    double ux=0,uy=0,uz=0,cx=0,cy=0,cz=0;
    for(int is=ss+tid;is<=se;is+=blockDim.x){
        double dx=0,dy=0,dz=0; seg_uind(CP[0],CP[1],CP[2],&SP[(SC[(is-1)*4]-1)*3],&SP[(SC[(is-1)*4+1]-1)*3],SG[is-1],Reg,RP[is-1],dx,dy,dz);
        double y,t; y=dx-cx;t=ux+y;cx=(t-ux)-y;ux=t; y=dy-cy;t=uy+y;cy=(t-uy)-y;uy=t; y=dz-cz;t=uz+y;cz=(t-uz)-y;uz=t;
    }
    __shared__ double sv[256][3],sc[256][3];
    sv[tid][0]=ux;sv[tid][1]=uy;sv[tid][2]=uz; sc[tid][0]=cx;sc[tid][1]=cy;sc[tid][2]=cz; __syncthreads();
    for(int s=blockDim.x/2;s>0;s>>=1){
        if(tid<s){ for(int k=0;k<3;k++){ double v2=sv[tid+s][k]+sc[tid+s][k]; double y=v2-sc[tid][k],t=sv[tid][k]+y; sc[tid][k]=(t-sv[tid][k])-y; sv[tid][k]=t; } }
        __syncthreads();
    }
    if(tid==0){ U[(icp-1)*3]+=sv[0][0]+sc[0][0]; U[(icp-1)*3+1]+=sv[0][1]+sc[0][1]; U[(icp-1)*3+2]+=sv[0][2]+sc[0][2]; }
}
static double *dC=0,*dP=0,*dG=0,*dR=0,*dU=0; static int*dS=0;
static long capC=0,capP=0,capSg=0,capR=0,capU=0,capSc=0;
static int useBlock=-1;
static void ensD(double**p,long*cap,long need){ if(*cap<need){ if(*p)cudaFree(*p); cudaMalloc((void**)p,need*sizeof(double)); *cap=need; } }
static void ensI(int**p,long*cap,long need){ if(*cap<need){ if(*p)cudaFree(*p); cudaMalloc((void**)p,need*sizeof(int)); *cap=need; } }

extern "C" void adk_fvw_uiseg(const int*cs_,const int*ce_,const double*CPs,const int*ss_,const int*se_,
    const double*SP,const int*SC,const double*SG,const int*Reg_,const double*RP,double*Uind){
    int cs=*cs_,ce=*ce_,ss=*ss_,se=*se_,Reg=*Reg_;
    adk_config_init();
    if(g_adk.reg_function>=0) Reg=g_adk.reg_function;                                  // 配置覆盖正则化模型
    if(g_adk.backend==ADK_CPU){ cpu_uiseg(cs,ce,CPs,ss,se,SP,SC,SG,Reg,RP,Uind); return; } // 后端=CPU 顺序(逐位等价Fortran)
    if(!g_reg){ g_reg=true; atexit(adk_fvw_report); }
    using clk=std::chrono::high_resolution_clock; auto ms=[](clk::time_point a,clk::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();};
    int maxip=0; for(int is=ss;is<=se;is++){ int a=SC[(is-1)*4],b=SC[(is-1)*4+1]; if(a>maxip)maxip=a; if(b>maxip)maxip=b; }
    ensD(&dC,&capC,3L*ce); ensD(&dP,&capP,3L*maxip); ensD(&dG,&capSg,se); ensD(&dR,&capR,se); ensD(&dU,&capU,3L*ce); ensI(&dS,&capSc,4L*se);
    auto t0=clk::now();
    cudaMemcpy(dC,CPs,3L*ce*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dP,SP,3L*maxip*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dS,SC,4L*se*4,cudaMemcpyHostToDevice);
    cudaMemcpy(dG,SG,se*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dR,RP,se*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dU,Uind,3L*ce*8,cudaMemcpyHostToDevice); // 现有值(累加基)
    cudaDeviceSynchronize(); auto t1=clk::now();
    int nC=ce-cs+1;
    if(g_adk.gpu_reduce==ADK_REDUCE_KAHAN)      k_kahan<<<nC,256>>>(cs,ce,dC,ss,se,dP,dS,dG,Reg,dR,dU);  // 精度最高的并行归约
    else if(g_adk.gpu_reduce==ADK_REDUCE_BLOCK) k_block<<<nC,256>>>(cs,ce,dC,ss,se,dP,dS,dG,Reg,dR,dU);  // 最快(可能漂移)
    else                                        k_thread<<<(nC+127)/128,128>>>(cs,ce,dC,ss,se,dP,dS,dG,Reg,dR,dU); // 顺序累加 bit-identical
    cudaDeviceSynchronize(); auto t2=clk::now();
    cudaMemcpy(Uind,dU,3L*ce*8,cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize(); auto t3=clk::now();
    g_th2d+=ms(t0,t1); g_tk+=ms(t1,t2); g_td2h+=ms(t2,t3); g_ncall++; g_totN2+=(double)nC*(se-ss+1);
}
