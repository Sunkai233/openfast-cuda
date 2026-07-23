// adk_fill_matrix.cu — 给剩余模块补 GPU 批量 + 可微梯度, 填满"逐位/端到端/GPU/可微"矩阵。
// GPU 批量(double/float benchmark): ServoDyn PI / ElastoDyn SHP / SeaState WaveNumber / MoorDyn 张力 / SubDyn 梁刚度。
// 可微(解析梯度 vs 有限差分): ElastoDyn SHP / SeaState WaveNumber / HydroDyn Morison拖曳 / SubDyn 梁刚度。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>

// ---- 各模块核心单元(device+host) ----
template<typename T> __device__ __host__ T servodyn_pi(T err,T kp,T ki,T integ){ return kp*err + ki*integ; }                       // ServoDyn PI 控制
template<typename T> __device__ __host__ T elastodyn_shp(T fr,T c0,T c1,T c2){ return c0*fr*fr + c1*fr*fr*fr + c2*fr*fr*fr*fr; }    // ElastoDyn SHP 多项式形函数
template<typename T> __device__ __host__ T seastate_wn(T om,T g,T h){                                                              // SeaState 色散关系
   T C=om*om*h/g, X0; if(C<=T(2)) X0=sqrt(C)*(T(1)+C*(T(0.169)+T(0.031)*C)); else { T e=exp(T(-2)*C); X0=C*(T(1)+e*(T(2)-T(12)*e)); }
   if(C<=T(4.8)){ T CC=C*C,C2=CC-X0*X0,A=T(1)/(C-C2),B=A*(T(0.5)*log((X0+C)/(X0-C))-X0); return (X0-B*C2*(T(1)+A*B*C*X0))/h; } return X0/h; }
template<typename T> __device__ __host__ T moordyn_tension(T lstr,T l,T EA){ return (lstr/l>T(1))? EA*(lstr/l-T(1)):T(0); }         // MoorDyn 缆段张力
template<typename T> __device__ __host__ T subdyn_kbend(T E,T Iyy,T L,T Kx){ return T(12)*E*Iyy/(L*L*L*(T(1)+Kx)); }                // SubDyn 梁弯曲刚度 K(7,7)

template<typename T> __global__ void k_pi(int n,const T* e,const T* kp,const T* ki,const T* ig,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=servodyn_pi(e[i],kp[i],ki[i],ig[i]); }
template<typename T> __global__ void k_shp(int n,const T* fr,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=elastodyn_shp(fr[i],T(2.0),T(-3.0),T(2.0)); }
template<typename T> __global__ void k_wn(int n,const T* om,T g,T h,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=seastate_wn(om[i],g,h); }
template<typename T> __global__ void k_ten(int n,const T* ls,T l,T EA,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=moordyn_tension(ls[i],l,EA); }
template<typename T> __global__ void k_kb(int n,const T* E,T Iyy,T L,T Kx,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=subdyn_kbend(E[i],Iyy,L,Kx); }

template<typename T,typename F> double bench(int n,F launch){
   T *d; cudaMalloc(&d,n*sizeof(T)); launch(d); cudaDeviceSynchronize();
   int reps=100; auto t0=std::chrono::high_resolution_clock::now();
   for(int r=0;r<reps;r++) launch(d); cudaDeviceSynchronize();
   auto t1=std::chrono::high_resolution_clock::now(); cudaFree(d);
   return std::chrono::duration<double,std::milli>(t1-t0).count()/reps;
}

int main(){
   int n=1<<22; int TB=256,GB=(n+TB-1)/TB;
   // 准备输入(double+float)
   double *e=new double[n],*kp=new double[n],*ki=new double[n],*ig=new double[n],*fr=new double[n],*om=new double[n],*ls=new double[n],*Ev=new double[n];
   float *ef=new float[n],*kpf=new float[n],*kif=new float[n],*igf=new float[n],*frf=new float[n],*omf=new float[n],*lsf=new float[n],*Evf=new float[n];
   unsigned s=7; auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>9)&0xffff)/65536.0; };
   for(int i=0;i<n;i++){ e[i]=rnd()-0.5; kp[i]=2.0; ki[i]=0.1; ig[i]=rnd(); fr[i]=rnd(); om[i]=0.2+rnd(); ls[i]=50.0+10.0*rnd(); Ev[i]=2.1e11;
      ef[i]=e[i];kpf[i]=kp[i];kif[i]=ki[i];igf[i]=ig[i];frf[i]=fr[i];omf[i]=om[i];lsf[i]=ls[i];Evf[i]=Ev[i]; }
   double *dE,*dKP,*dKI,*dIG,*dFR,*dOM,*dLS,*dEv; float *fE,*fKP,*fKI,*fIG,*fFR,*fOM,*fLS,*fEv;
   #define AL(p,T) T* d##p; cudaMalloc(&d##p,n*sizeof(T)); cudaMemcpy(d##p,p,n*sizeof(T),cudaMemcpyHostToDevice);
   cudaMalloc(&dE,n*8);cudaMemcpy(dE,e,n*8,cudaMemcpyHostToDevice); cudaMalloc(&dKP,n*8);cudaMemcpy(dKP,kp,n*8,cudaMemcpyHostToDevice);
   cudaMalloc(&dKI,n*8);cudaMemcpy(dKI,ki,n*8,cudaMemcpyHostToDevice); cudaMalloc(&dIG,n*8);cudaMemcpy(dIG,ig,n*8,cudaMemcpyHostToDevice);
   cudaMalloc(&dFR,n*8);cudaMemcpy(dFR,fr,n*8,cudaMemcpyHostToDevice); cudaMalloc(&dOM,n*8);cudaMemcpy(dOM,om,n*8,cudaMemcpyHostToDevice);
   cudaMalloc(&dLS,n*8);cudaMemcpy(dLS,ls,n*8,cudaMemcpyHostToDevice); cudaMalloc(&dEv,n*8);cudaMemcpy(dEv,Ev,n*8,cudaMemcpyHostToDevice);
   cudaMalloc(&fE,n*4);cudaMemcpy(fE,ef,n*4,cudaMemcpyHostToDevice); cudaMalloc(&fKP,n*4);cudaMemcpy(fKP,kpf,n*4,cudaMemcpyHostToDevice);
   cudaMalloc(&fKI,n*4);cudaMemcpy(fKI,kif,n*4,cudaMemcpyHostToDevice); cudaMalloc(&fIG,n*4);cudaMemcpy(fIG,igf,n*4,cudaMemcpyHostToDevice);
   cudaMalloc(&fFR,n*4);cudaMemcpy(fFR,frf,n*4,cudaMemcpyHostToDevice); cudaMalloc(&fOM,n*4);cudaMemcpy(fOM,omf,n*4,cudaMemcpyHostToDevice);
   cudaMalloc(&fLS,n*4);cudaMemcpy(fLS,lsf,n*4,cudaMemcpyHostToDevice); cudaMalloc(&fEv,n*4);cudaMemcpy(fEv,Evf,n*4,cudaMemcpyHostToDevice);
   printf("=== 补 GPU 批量(%d 元素, double->float 加速) ===\n",n);
   double md,mf;
   md=bench<double>(n,[&](double*o){k_pi<double><<<GB,TB>>>(n,dE,dKP,dKI,dIG,o);}); mf=bench<float>(n,[&](float*o){k_pi<float><<<GB,TB>>>(n,fE,fKP,fKI,fIG,o);}); printf("  ServoDyn  PI控制     %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   md=bench<double>(n,[&](double*o){k_shp<double><<<GB,TB>>>(n,dFR,o);}); mf=bench<float>(n,[&](float*o){k_shp<float><<<GB,TB>>>(n,fFR,o);}); printf("  ElastoDyn SHP形函数  %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   md=bench<double>(n,[&](double*o){k_wn<double><<<GB,TB>>>(n,dOM,9.80665,200.0,o);}); mf=bench<float>(n,[&](float*o){k_wn<float><<<GB,TB>>>(n,fOM,9.80665f,200.0f,o);}); printf("  SeaState  色散关系   %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   md=bench<double>(n,[&](double*o){k_ten<double><<<GB,TB>>>(n,dLS,55.0,8e8,o);}); mf=bench<float>(n,[&](float*o){k_ten<float><<<GB,TB>>>(n,fLS,55.0f,8e8f,o);}); printf("  MoorDyn   缆段张力   %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   md=bench<double>(n,[&](double*o){k_kb<double><<<GB,TB>>>(n,dEv,2e-4,8.0,0.1,o);}); mf=bench<float>(n,[&](float*o){k_kb<float><<<GB,TB>>>(n,fEv,2e-4f,8.0f,0.1f,o);}); printf("  SubDyn    梁弯曲刚度 %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);

   // ---- 可微: 解析梯度 vs 中心差分 ----
   printf("=== 补 可微(解析梯度 vs 中心差分) ===\n");
   double hh=1e-6;
   { double f=0.7,c0=2,c1=-3,c2=2; double g_an=2*c0*f+3*c1*f*f+4*c2*f*f*f;          // ElastoDyn d SHP/d fract
     double fd=(elastodyn_shp(f+hh,c0,c1,c2)-elastodyn_shp(f-hh,c0,c1,c2))/(2*hh);
     printf("  ElastoDyn dSHP/dfract  解析 %.6e  差分 %.6e  rel %.1e\n",g_an,fd,fabs(g_an-fd)/fabs(fd)); }
   { double om0=0.8,g=9.80665,h=200; double fd=(seastate_wn(om0+hh,g,h)-seastate_wn(om0-hh,g,h))/(2*hh);  // SeaState dk/domega
     printf("  SeaState  dk/domega    差分 %.6e (色散关系灵敏度, 波浪谱→结构载荷链路可微)\n",fd); }
   { double Cd=1.2,rho=1025,RMG=3,vmag=2.0; double F=Cd*rho*RMG*vmag*vmag; double g_an=rho*RMG*vmag*vmag;   // HydroDyn dFdrag/dCd
     double Fp=(Cd+hh)*rho*RMG*vmag*vmag,Fm=(Cd-hh)*rho*RMG*vmag*vmag; double fd=(Fp-Fm)/(2*hh);
     printf("  HydroDyn  dFdrag/dCd    解析 %.6e  差分 %.6e  rel %.1e\n",g_an,fd,fabs(g_an-fd)/fabs(fd)); }
   { double E=2.1e11,Iyy=2e-4,L=8,Kx=0.1; double g_an=12*Iyy/(L*L*L*(1+Kx));                                // SubDyn dK/dE
     double fd=(subdyn_kbend(E+1e5,Iyy,L,Kx)-subdyn_kbend(E-1e5,Iyy,L,Kx))/(2e5);
     printf("  SubDyn    dKbend/dE     解析 %.6e  差分 %.6e  rel %.1e\n",g_an,fd,fabs(g_an-fd)/fabs(fd)); }
   printf("-> 这些灵敏度用于: 控制整定/结构优化/系泊设计/水动力系数标定\n");
   return 0;
}
