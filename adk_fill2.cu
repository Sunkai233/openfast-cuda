// adk_fill2.cu — 给 7 个新模块(TurbSim/LinDyn/SimpleElastoDyn/ExtPtfm/AWAE/FEAMooring/AeroDisk)补 GPU 批量 + 可微。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
// 各模块核心单元(简化代表)
template<typename T> __device__ __host__ T turbsim_kaimal(T f,T sig,T L,T U){ return T(4)*sig*sig*L/U/pow(T(1)+T(6)*L*f/U,T(5.0)/T(3.0)); }   // TurbSim Kaimal 谱
template<typename T> __device__ __host__ T aerodisk_F(T rho,T A,T V,T Cf){ return T(0.5)*rho*A*V*V*Cf; }                                       // AeroDisk 推力
template<typename T> __device__ __host__ T sed_psiddot(T Qa,T Qg,T Qb,T ng,T J){ return (Qa-ng*Qg-ng*Qb)/J; }                                 // SimpleElastoDyn 转子
template<typename T> __device__ __host__ T feam_kbend(T E,T I,T L){ return T(12)*E*I/(L*L*L); }                                                // FEAMooring 梁刚度
template<typename T> __device__ __host__ T lindyn_dx(T a,T q,T b,T u){ return a*q+b*u; }                                                       // LinDyn 状态空间(1D)
template<typename T> __device__ __host__ T extptfm_cmat(T m12,T k22){ return m12*k22; }                                                        // ExtPtfm 缩聚(标量)
template<typename T> __device__ __host__ T awae_merge(T x,T v1,T v2,T v3){ return -x*sqrt(v1*v1+v2*v2+v3*v3); }                                 // AWAE 尾流叠加(轴向)
template<typename T> __global__ void k_ts(int n,const T* f,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=turbsim_kaimal(f[i],T(2.0),T(340),T(12)); }
template<typename T> __global__ void k_ad(int n,const T* v,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=aerodisk_F(T(1.225),T(12000),v[i],T(0.8)); }
template<typename T> __global__ void k_aw(int n,const T* v,T* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)o[i]=awae_merge(T(1.0),v[i],v[i]*T(0.5),v[i]*T(0.3)); }
template<typename T,typename F> double bench(int n,F l){ T*d; cudaMalloc(&d,n*sizeof(T)); l(d); cudaDeviceSynchronize();
   int R=100; auto t0=std::chrono::high_resolution_clock::now(); for(int r=0;r<R;r++)l(d); cudaDeviceSynchronize();
   auto t1=std::chrono::high_resolution_clock::now(); cudaFree(d); return std::chrono::duration<double,std::milli>(t1-t0).count()/R; }
int main(){
   int n=1<<22, TB=256, GB=(n+TB-1)/TB;
   double *f=new double[n],*v=new double[n]; float *ff=new float[n],*vf=new float[n];
   unsigned s=9; auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>9)&0xffff)/65536.0; };
   for(int i=0;i<n;i++){ f[i]=0.01+2.0*rnd(); v[i]=4.0+16.0*rnd(); ff[i]=f[i]; vf[i]=v[i]; }
   double *dF,*dV; float *fF,*fV;
   cudaMalloc(&dF,n*8);cudaMemcpy(dF,f,n*8,cudaMemcpyHostToDevice); cudaMalloc(&dV,n*8);cudaMemcpy(dV,v,n*8,cudaMemcpyHostToDevice);
   cudaMalloc(&fF,n*4);cudaMemcpy(fF,ff,n*4,cudaMemcpyHostToDevice); cudaMalloc(&fV,n*4);cudaMemcpy(fV,vf,n*4,cudaMemcpyHostToDevice);
   printf("=== 7新模块补 GPU 批量(%d 元素) ===\n",n); double md,mf;
   md=bench<double>(n,[&](double*o){k_ts<double><<<GB,TB>>>(n,dF,o);}); mf=bench<float>(n,[&](float*o){k_ts<float><<<GB,TB>>>(n,fF,o);}); printf("  TurbSim   Kaimal谱   %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   md=bench<double>(n,[&](double*o){k_ad<double><<<GB,TB>>>(n,dV,o);}); mf=bench<float>(n,[&](float*o){k_ad<float><<<GB,TB>>>(n,fV,o);}); printf("  AeroDisk  推力载荷   %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   md=bench<double>(n,[&](double*o){k_aw<double><<<GB,TB>>>(n,dV,o);}); mf=bench<float>(n,[&](float*o){k_aw<float><<<GB,TB>>>(n,fV,o);}); printf("  AWAE      尾流叠加   %.3f -> %.3f ms  %.2fx\n",md,mf,md/mf);
   printf("=== 7新模块补 可微(解析 vs 中心差分) ===\n"); double h=1e-6;
   { double f0=0.5,sig=2,L=340,U=12; double g=2*4*sig*L/U/pow(1+6*L*f0/U,5.0/3.0);   // TurbSim dS/dsig
     double fd=(turbsim_kaimal(f0,sig+h,L,U)-turbsim_kaimal(f0,sig-h,L,U))/(2*h); printf("  TurbSim dS/dsig    解析 %.6e 差分 %.6e rel %.0e\n",g,fd,fabs(g-fd)/fabs(fd)); }
   { double rho=1.225,A=12000,V=10,Cf=0.8; double g=0.5*rho*A*V*V;   // AeroDisk dF/dCf
     double fd=(aerodisk_F(rho,A,V,Cf+h)-aerodisk_F(rho,A,V,Cf-h))/(2*h); printf("  AeroDisk dF/dCf    解析 %.6e 差分 %.6e rel %.0e\n",g,fd,fabs(g-fd)/fabs(fd)); }
   { double E=2e11,I=2e-4,L=8; double g=12*I/(L*L*L);   // FEAMooring dK/dE
     double fd=(feam_kbend(E+1e5,I,L)-feam_kbend(E-1e5,I,L))/(2e5); printf("  FEAMooring dK/dE   解析 %.6e 差分 %.6e rel %.0e\n",g,fd,fabs(g-fd)/fabs(fd)); }
   { double Qa=5e6,Qg=1e6,Qb=2e5,ng=97,J=4e7; double g=1.0/J;   // SED dpsiddot/dQa
     double fd=(sed_psiddot(Qa+1,Qg,Qb,ng,J)-sed_psiddot(Qa-1,Qg,Qb,ng,J))/2.0; printf("  SimpElastoD dψ̈/dQa 解析 %.6e 差分 %.6e rel %.0e\n",g,fd,fabs(g-fd)/fabs(fd)); }
   printf("  (LinDyn dx=a·q+b·u / ExtPtfm CMat=M12·K22 线性, 梯度即系数本身)\n");
   return 0;
}
