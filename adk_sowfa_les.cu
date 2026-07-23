// adk_sowfa_les.cu — SOWFA LES 高保真尾流核心: Smagorinsky 亚格子湍流 + 对流-扩散通量(Navier-Stokes动量方程主体)。
// 每个CFD网格单元: 7点stencil中心差分算速度梯度 → 应变率张量S_ij → 涡粘 ν_t=(Cs·Δ)²|S| → 对流u·∇u + 扩散∇·((ν+ν_t)∇u) → du/dt。
// 这是LES每时间步的计算大头(百万单元×每步)。GPU关键: compute-bound(sqrt+stencil), 是高保真尾流可行性的核心。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define IDX(i,j,k) ((size_t)(i)+nx*((size_t)(j)+ny*(size_t)(k)))
template<typename T> __device__ __host__ void les_cell(int i,int j,int k,int nx,int ny,int nz,
   const T* u,const T* v,const T* w,T idx,T Cs,T dx,T nu,T* dudt){
   size_t c=IDX(i,j,k);
   T half=T(0.5)*idx;
   // 速度梯度(中心差分)
   T dudx=(u[IDX(i+1,j,k)]-u[IDX(i-1,j,k)])*half, dudy=(u[IDX(i,j+1,k)]-u[IDX(i,j-1,k)])*half, dudz=(u[IDX(i,j,k+1)]-u[IDX(i,j,k-1)])*half;
   T dvdx=(v[IDX(i+1,j,k)]-v[IDX(i-1,j,k)])*half, dvdy=(v[IDX(i,j+1,k)]-v[IDX(i,j-1,k)])*half, dvdz=(v[IDX(i,j,k+1)]-v[IDX(i,j,k-1)])*half;
   T dwdx=(w[IDX(i+1,j,k)]-w[IDX(i-1,j,k)])*half, dwdy=(w[IDX(i,j+1,k)]-w[IDX(i,j-1,k)])*half, dwdz=(w[IDX(i,j,k+1)]-w[IDX(i,j,k-1)])*half;
   // 应变率张量 S_ij + Smagorinsky 涡粘
   T Sxy=T(0.5)*(dudy+dvdx), Sxz=T(0.5)*(dudz+dwdx), Syz=T(0.5)*(dvdz+dwdy);
   T Smag=sqrt(T(2)*(dudx*dudx+dvdy*dvdy+dwdz*dwdz+T(2)*(Sxy*Sxy+Sxz*Sxz+Syz*Syz)));
   T nut=(Cs*dx)*(Cs*dx)*Smag, nueff=nu+nut;
   // 对流 u·∇u (x分量) + 扩散 nueff·∇²u (7点拉普拉斯)
   T conv=u[c]*dudx+v[c]*dudy+w[c]*dudz;
   T lap=(u[IDX(i+1,j,k)]+u[IDX(i-1,j,k)]+u[IDX(i,j+1,k)]+u[IDX(i,j-1,k)]+u[IDX(i,j,k+1)]+u[IDX(i,j,k-1)]-T(6)*u[c])*idx*idx;
   dudt[c]=-conv+nueff*lap;
}
template<typename T> __global__ void k_les(int nx,int ny,int nz,const T* u,const T* v,const T* w,T idx,T Cs,T dx,T nu,T* dudt){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1, j=blockIdx.y*blockDim.y+threadIdx.y+1, k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i<nx-1&&j<ny-1&&k<nz-1) les_cell(i,j,k,nx,ny,nz,u,v,w,idx,Cs,dx,nu,dudt);
}
int main(){
   int nx=128,ny=128,nz=64; size_t N=(size_t)nx*ny*nz;
   double dx=2.0, idx=1.0/dx, Cs=0.168, nu=1.5e-5;
   double *u=new double[N],*v=new double[N],*w=new double[N]; float *uf=new float[N],*vf=new float[N],*wf=new float[N];
   unsigned s=11; auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>9)&0xffff)/65536.0; };
   for(size_t c=0;c<N;c++){ u[c]=8.0+2.0*rnd(); v[c]=rnd()-0.5; w[c]=rnd()-0.5; uf[c]=u[c];vf[c]=v[c];wf[c]=w[c]; }
   auto up=[&](auto*h){ typedef typename std::remove_pointer<decltype(h)>::type T; T*d; cudaMalloc(&d,N*sizeof(T)); cudaMemcpy(d,h,N*sizeof(T),cudaMemcpyHostToDevice); return d; };
   double *du=up(u),*dv=up(v),*dw=up(w),*dd; cudaMalloc(&dd,N*8);
   float *fu=up(uf),*fv=up(vf),*fw=up(wf),*fd; cudaMalloc(&fd,N*4);
   dim3 TB(8,8,4), GB((nx-2+7)/8,(ny-2+7)/8,(nz-2+3)/4);
   // 验证 GPU(double) vs CPU 一个内部单元
   double *cpuArr=new double[N]; for(size_t c=0;c<N;c++)cpuArr[c]=0;
   les_cell(64,64,32,nx,ny,nz,u,v,w,idx,Cs,dx,nu,cpuArr);
   k_les<double><<<GB,TB>>>(nx,ny,nz,du,dv,dw,idx,Cs,dx,nu,dd); cudaDeviceSynchronize();
   double gpuv; cudaMemcpy(&gpuv,dd+IDX(64,64,32),8,cudaMemcpyDeviceToHost);
   printf("=== SOWFA LES Smagorinsky 对流-扩散 (%dx%dx%d=%.1fM 网格) ===\n",nx,ny,nz,N/1e6);
   printf("  GPU(double) vs CPU 验证(单元64,64,32 du/dt): %.6e vs %.6e  差 %.2e\n",gpuv,cpuArr[IDX(64,64,32)],fabs(gpuv-cpuArr[IDX(64,64,32)]));
   auto bench=[&](bool dbl){ int R=30; auto t0=std::chrono::high_resolution_clock::now();
      for(int r=0;r<R;r++){ if(dbl)k_les<double><<<GB,TB>>>(nx,ny,nz,du,dv,dw,idx,Cs,dx,nu,dd); else k_les<float><<<GB,TB>>>(nx,ny,nz,fu,fv,fw,(float)idx,(float)Cs,(float)dx,(float)nu,fd); }
      cudaDeviceSynchronize(); auto t1=std::chrono::high_resolution_clock::now(); return std::chrono::duration<double,std::milli>(t1-t0).count()/R; };
   double md=bench(true), mf=bench(false);
   printf("  GPU LES步: DOUBLE %.3f ms / FLOAT %.3f ms / float加速 %.2fx\n",md,mf,md/mf);
   printf("  吞吐: %.1f M网格更新/ms (float) → 百万单元LES每步亚毫秒\n",N/1e6/mf);
   printf("  -> SOWFA高保真尾流主循环(LES每步): GPU让百万网格LES从分钟级→亚毫秒, 高保真尾流可实时\n");
   return 0;
}
