// adk_inflow_ice_gpu.cu — 给 InflowWind + IceDyn 补 GPU 批量 + 可微。
// GPU 批量(double/float): 均匀风速(全场网格点求值) / 冰挤压力(多冰况). 可微: dV/dShrV(风剖面优化) / dF/dd(冰-结构耦合灵敏度)。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
template<typename T> __device__ __host__ T uniform_vel(T z,T RefH,T RefL,T VelH,T ShrV,T ShrH,T LinShrV,T VelGust){
   return VelH*(pow(z/RefH,ShrV) + (ShrH*z + LinShrV*(z-RefH))/RefL) + VelGust;     // 幂律+线性剪切+阵风
}
template<typename T> __device__ __host__ T iceforce(T d,T R,T h,T Cpa,T dpa,T dxc){
   if(d<dxc) return T(0);
   if(d<R) return Cpa*pow(2*h*pow(R*R-(R-d)*(R-d),T(0.5)),dpa+1)*T(1e6);
   return Cpa*pow(2*R*h,dpa+1)*T(1e6);
}
template<typename T> __global__ void k_wind(int n,const T* z,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=uniform_vel(z[i],T(90),T(125),T(12),T(0.14),T(0.02),T(0.01),T(0.5)); }
template<typename T> __global__ void k_ice(int n,const T* d,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=iceforce(d[i],T(3),T(0.5),T(1.1),T(-0.16),T(0.05)); }
template<typename T,typename F> double bench(int n,F launch){ T*d; cudaMalloc(&d,n*sizeof(T)); launch(d); cudaDeviceSynchronize();
   int R=100; auto t0=std::chrono::high_resolution_clock::now(); for(int r=0;r<R;r++)launch(d); cudaDeviceSynchronize();
   auto t1=std::chrono::high_resolution_clock::now(); cudaFree(d); return std::chrono::duration<double,std::milli>(t1-t0).count()/R; }
int main(){
   int n=1<<22, TB=256, GB=(n+TB-1)/TB;
   double *z=new double[n],*dd=new double[n]; float *zf=new float[n],*ddf=new float[n];
   unsigned s=3; auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>9)&0xffff)/65536.0; };
   for(int i=0;i<n;i++){ z[i]=30.0+120.0*rnd(); dd[i]=3.0*rnd(); zf[i]=z[i]; ddf[i]=dd[i]; }
   double *dZ,*dD; float *fZ,*fD;
   cudaMalloc(&dZ,n*8);cudaMemcpy(dZ,z,n*8,cudaMemcpyHostToDevice); cudaMalloc(&dD,n*8);cudaMemcpy(dD,dd,n*8,cudaMemcpyHostToDevice);
   cudaMalloc(&fZ,n*4);cudaMemcpy(fZ,zf,n*4,cudaMemcpyHostToDevice); cudaMalloc(&fD,n*4);cudaMemcpy(fD,ddf,n*4,cudaMemcpyHostToDevice);
   printf("=== InflowWind+IceDyn 补 GPU 批量(%d 元素) ===\n",n);
   double md,mf;
   md=bench<double>(n,[&](double*o){k_wind<double><<<GB,TB>>>(n,dZ,o);}); mf=bench<float>(n,[&](float*o){k_wind<float><<<GB,TB>>>(n,fZ,o);}); printf("  InflowWind 均匀风速  %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   md=bench<double>(n,[&](double*o){k_ice<double><<<GB,TB>>>(n,dD,o);}); mf=bench<float>(n,[&](float*o){k_ice<float><<<GB,TB>>>(n,fD,o);}); printf("  IceDyn     冰挤压力  %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   printf("=== 补 可微(解析 vs 中心差分) ===\n");
   double hh=1e-6;
   { double z0=70,RefH=90,RefL=125,VelH=12,ShrV=0.14,ShrH=0.02,LinShrV=0.01,VG=0.5;
     double g_an=VelH*pow(z0/RefH,ShrV)*log(z0/RefH);                                       // dV/dShrV 解析
     double fd=(uniform_vel(z0,RefH,RefL,VelH,ShrV+hh,ShrH,LinShrV,VG)-uniform_vel(z0,RefH,RefL,VelH,ShrV-hh,ShrH,LinShrV,VG))/(2*hh);
     printf("  InflowWind dV/dShrV  解析 %.6e  差分 %.6e  rel %.1e (风剖面拟合/雷达反演)\n",g_an,fd,fabs(g_an-fd)/fabs(fd)); }
   { double d0=1.5,R=3,h=0.5,Cpa=1.1,dpa=-0.16,dxc=0.05;
     double fd=(iceforce(d0+hh,R,h,Cpa,dpa,dxc)-iceforce(d0-hh,R,h,Cpa,dpa,dxc))/(2*hh);
     printf("  IceDyn     dF/dd     差分 %.6e (冰-结构耦合刚度, 冰致振动分析)\n",fd); }
   return 0;
}
