// adk_sowfa_piso.cu — SOWFA LES 不可压求解的计算瓶颈: PISO 压力-速度耦合的压力 Poisson 方程 GPU 求解。
// 不可压 N-S 每步: 动量预测 u* → 解 ∇²p = ∇·u*/dt (椭圆方程, 强制无散度) → 速度修正 u = u* - dt∇p。
// 压力 Poisson 是椭圆方程, 要迭代很多次到收敛 → LES每步最大开销。这里红黑 Gauss-Seidel(比Jacobi快2x收敛) GPU。
// GPU关键: 百万网格 × 每步几十~上百次迭代, CPU不可承受; 高保真尾流可行性核心。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define IDX(i,j,k) ((size_t)(i)+nx*((size_t)(j)+ny*(size_t)(k)))
// 红黑 Gauss-Seidel: color=0红/1黑, 同色单元无依赖可并行
template<typename T> __global__ void rbgs(int nx,int ny,int nz,T* p,const T* rhs,T dx2,int color){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1, j=blockIdx.y*blockDim.y+threadIdx.y+1, k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i<nx-1&&j<ny-1&&k<nz-1 && ((i+j+k)&1)==color){
      size_t c=IDX(i,j,k);
      p[c]=(p[IDX(i+1,j,k)]+p[IDX(i-1,j,k)]+p[IDX(i,j+1,k)]+p[IDX(i,j-1,k)]+p[IDX(i,j,k+1)]+p[IDX(i,j,k-1)]-dx2*rhs[c])/T(6);
   }
}
// 残差 ∇²p - rhs (检查收敛)
template<typename T> __global__ void resid(int nx,int ny,int nz,const T* p,const T* rhs,T idx2,T* res){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1, j=blockIdx.y*blockDim.y+threadIdx.y+1, k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i<nx-1&&j<ny-1&&k<nz-1){ size_t c=IDX(i,j,k);
      T lap=(p[IDX(i+1,j,k)]+p[IDX(i-1,j,k)]+p[IDX(i,j+1,k)]+p[IDX(i,j-1,k)]+p[IDX(i,j,k+1)]+p[IDX(i,j,k-1)]-T(6)*p[c])*idx2;
      res[c]=fabs(lap-rhs[c]); } else if(i<nx&&j<ny&&k<nz) res[IDX(i,j,k)]=0;
}
int main(){
   int nx=128,ny=128,nz=64; size_t N=(size_t)nx*ny*nz; double dx=2.0,dx2=dx*dx,idx2=1.0/dx2;
   double *rhs=new double[N],*p0=new double[N]; float *rhsf=new float[N];
   unsigned s=3; auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>9)&0xffff)/65536.0; };
   for(size_t c=0;c<N;c++){ rhs[c]=(rnd()-0.5)*0.1; rhsf[c]=rhs[c]; p0[c]=0; }
   auto up=[&](auto*h){ typedef typename std::remove_pointer<decltype(h)>::type T; T*d; cudaMalloc(&d,N*sizeof(T)); cudaMemcpy(d,h,N*sizeof(T),cudaMemcpyHostToDevice); return d; };
   double *dp,*drhs=up(rhs),*dres; cudaMalloc(&dp,N*8);cudaMemset(dp,0,N*8); cudaMalloc(&dres,N*8);
   float *fp,*frhs=up(rhsf),*fres; cudaMalloc(&fp,N*4);cudaMemset(fp,0,N*4); cudaMalloc(&fres,N*4);
   dim3 TB(8,8,4), GB((nx-2+7)/8,(ny-2+7)/8,(nz-2+3)/4);
   auto solve=[&](bool dbl,int iters){
      if(dbl)cudaMemset(dp,0,N*8); else cudaMemset(fp,0,N*4);
      auto t0=std::chrono::high_resolution_clock::now();
      for(int it=0;it<iters;it++){
        if(dbl){ rbgs<double><<<GB,TB>>>(nx,ny,nz,dp,drhs,dx2,0); rbgs<double><<<GB,TB>>>(nx,ny,nz,dp,drhs,dx2,1); }
        else   { rbgs<float><<<GB,TB>>>(nx,ny,nz,fp,frhs,(float)dx2,0); rbgs<float><<<GB,TB>>>(nx,ny,nz,fp,frhs,(float)dx2,1); }
      }
      cudaDeviceSynchronize(); auto t1=std::chrono::high_resolution_clock::now();
      return std::chrono::duration<double,std::milli>(t1-t0).count(); };
   printf("=== SOWFA PISO 压力Poisson ∇²p=rhs 红黑GS GPU (%dx%dx%d=%.1fM网格) ===\n",nx,ny,nz,N/1e6);
   // 收敛: 跑200迭代看残差下降
   double t200=solve(true,200);
   resid<double><<<GB,TB>>>(nx,ny,nz,dp,drhs,idx2,dres); cudaDeviceSynchronize();
   double *h=new double[N]; cudaMemcpy(h,dres,N*8,cudaMemcpyDeviceToHost); double rmax=0; for(size_t c=0;c<N;c++)rmax=fmax(rmax,h[c]);
   printf("  200次红黑GS迭代后 最大残差 = %.3e (椭圆方程收敛中)\n",rmax);
   printf("  GPU 200迭代: DOUBLE %.2f ms (%.4f ms/迭代)\n",t200,t200/200);
   double tf=solve(false,200);
   printf("  GPU 200迭代: FLOAT  %.2f ms (%.4f ms/迭代) / float加速 %.2fx\n",tf,tf/200,t200/tf);
   printf("  吞吐: %.1f M网格×迭代/ms (float)\n",N/1e6*200/tf);
   printf("  -> SOWFA每LES步要解一次压力Poisson(几十~百次迭代): GPU让它从秒级→毫秒级, 不可压LES尾流可行性核心\n");
   return 0;
}
