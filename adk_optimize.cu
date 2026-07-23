// adk_optimize.cu — 生产模式 GPU 极限优化: compute-bound 内核(超越函数)标准 float vs --use_fast_math。
// 编译两次: 标准(g++默认libm)与 -DFAST --use_fast_math(GPU硬件快速近似 __powf/__expf 等)。生产部署性能上限。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
__device__ float ts(float f,float sg,float L,float U){ return 4.0f*sg*sg*L/U/powf(1.0f+6.0f*L*f/U,5.0f/3.0f); }   // TurbSim Kaimal 谱
__device__ float sea(float om,float g,float h){ float C=om*om*h/g,X0;
   if(C<=2.0f)X0=sqrtf(C)*(1.0f+C*(0.169f+0.031f*C)); else{float e=expf(-2.0f*C);X0=C*(1.0f+e*(2.0f-12.0f*e));}
   if(C<=4.8f){float CC=C*C,C2=CC-X0*X0,A=1.0f/(C-C2),B=A*(0.5f*logf((X0+C)/(X0-C))-X0);return (X0-B*C2*(1.0f+A*B*C*X0))/h;} return X0/h; }
__global__ void kts(int n,const float* f,float* o){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)o[i]=ts(f[i],2.0f,340.0f,12.0f);}
__global__ void ksea(int n,const float* f,float* o){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)o[i]=sea(f[i],9.80665f,200.0f);}
int main(){
   int n=1<<23,TB=256,GB=(n+TB-1)/TB;
   float*f=new float[n]; for(int i=0;i<n;i++)f[i]=0.1f+2.0f*((i*16807)%1000)/1000.0f;
   float*d,*o; cudaMalloc(&d,n*4);cudaMalloc(&o,n*4);cudaMemcpy(d,f,n*4,cudaMemcpyHostToDevice);
   kts<<<GB,TB>>>(n,d,o); cudaDeviceSynchronize();
   int R=200; auto t0=std::chrono::high_resolution_clock::now(); for(int r=0;r<R;r++)kts<<<GB,TB>>>(n,d,o); cudaDeviceSynchronize();
   auto t1=std::chrono::high_resolution_clock::now(); double mts=std::chrono::duration<double,std::milli>(t1-t0).count()/R;
   ksea<<<GB,TB>>>(n,d,o); cudaDeviceSynchronize();
   t0=std::chrono::high_resolution_clock::now(); for(int r=0;r<R;r++)ksea<<<GB,TB>>>(n,d,o); cudaDeviceSynchronize();
   t1=std::chrono::high_resolution_clock::now(); double msea=std::chrono::duration<double,std::milli>(t1-t0).count()/R;
#ifdef FAST
   printf("[fast_math 生产极限] TurbSim谱 %.4f ms   SeaState色散 %.4f ms  (8.4M元素)\n",mts,msea);
#else
   printf("[标准 float]         TurbSim谱 %.4f ms   SeaState色散 %.4f ms  (8.4M元素)\n",mts,msea);
#endif
   return 0;
}
