// adk_wd_gpu.cu — 给 WakeDynamics(FAST.Farm 风电场尾流)补 GPU 批量 + 可微。
// GPU 批量(double/float): 多尾流面并行算质量流/动量流积分(风电场多风机多尾流面尺度). 可微: d(动量流)/d(风速缩放)(尾流标定/优化)。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
template<typename T> __device__ __host__ void wd_flux(int nr,T dr,const T* Vx,const T* r,T* mass,T* mtm){
   const T PI=T(3.141592653589793); T m1=T(0),m2=T(0);
   for(int i=1;i<nr;i++){ m1+=PI*dr*(Vx[i]*r[i]+Vx[i-1]*r[i-1]); m2+=PI*dr*(Vx[i]*Vx[i]*r[i]+Vx[i-1]*Vx[i-1]*r[i-1]); }
   *mass=m1; *mtm=m2;
}
template<typename T> __global__ void k_wd(int n,int nr,T dr,const T* Vx,const T* r,T* mass,T* mtm){
   int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
   wd_flux(nr,dr,Vx+(size_t)i*nr,r,mass+i,mtm+i);
}
template<typename T,typename F> double bench(int n,F launch){ T*ma;T*mt; cudaMalloc(&ma,n*sizeof(T)); cudaMalloc(&mt,n*sizeof(T)); launch(ma,mt); cudaDeviceSynchronize();
   int R=100; auto t0=std::chrono::high_resolution_clock::now(); for(int r=0;r<R;r++)launch(ma,mt); cudaDeviceSynchronize();
   auto t1=std::chrono::high_resolution_clock::now(); cudaFree(ma);cudaFree(mt); return std::chrono::duration<double,std::milli>(t1-t0).count()/R; }
int main(){
   int nr=64, n=1<<18, TB=256, GB=(n+TB-1)/TB; double dr=5.0;
   double *Vx=new double[(size_t)n*nr],*r=new double[nr]; float *Vxf=new float[(size_t)n*nr],*rf=new float[nr];
   unsigned s=5; auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>9)&0xffff)/65536.0; };
   for(int i=0;i<nr;i++){ r[i]=dr*i; rf[i]=r[i]; }
   for(size_t i=0;i<(size_t)n*nr;i++){ double v=-8.0*rnd(); Vx[i]=v; Vxf[i]=v; }
   double *dVx,*dr_; float *fVx,*fr;
   cudaMalloc(&dVx,(size_t)n*nr*8);cudaMemcpy(dVx,Vx,(size_t)n*nr*8,cudaMemcpyHostToDevice); cudaMalloc(&dr_,nr*8);cudaMemcpy(dr_,r,nr*8,cudaMemcpyHostToDevice);
   cudaMalloc(&fVx,(size_t)n*nr*4);cudaMemcpy(fVx,Vxf,(size_t)n*nr*4,cudaMemcpyHostToDevice); cudaMalloc(&fr,nr*4);cudaMemcpy(fr,rf,nr*4,cudaMemcpyHostToDevice);
   printf("=== WakeDynamics 补 GPU 批量(%d 尾流面 × %d 径向点) ===\n",n,nr);
   double md=bench<double>(n,[&](double*ma,double*mt){k_wd<double><<<GB,TB>>>(n,nr,5.0,dVx,dr_,ma,mt);});
   double mf=bench<float>(n,[&](float*ma,float*mt){k_wd<float><<<GB,TB>>>(n,nr,5.0f,fVx,fr,ma,mt);});
   printf("  尾流质量流+动量流积分  %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   printf("=== 补 可微: d(动量流)/d(风速缩放 s) 解析 vs 中心差分 ===\n");
   // 动量流对 Vx 整体缩放 s: M(s)=s²·M(1) -> dM/ds=2s·M(1)
   double m1,m2; wd_flux(nr,5.0,Vx,r,&m1,&m2); double s0=1.0, g_an=2.0*s0*m2;
   double hh=1e-6; double *Vp=new double[nr],*Vm=new double[nr]; double mp1,mp2,mm1,mm2;
   for(int i=0;i<nr;i++){ Vp[i]=(s0+hh)*Vx[i]; Vm[i]=(s0-hh)*Vx[i]; }
   wd_flux(nr,5.0,Vp,r,&mp1,&mp2); wd_flux(nr,5.0,Vm,r,&mm1,&mm2); double fd=(mp2-mm2)/(2*hh);
   printf("  d(动量流)/ds 解析 %.6e  差分 %.6e  rel %.1e (尾流模型标定/风场优化)\n",g_an,fd,fabs(g_an-fd)/fabs(fd));
   return 0;
}
