// adk_sowfa_graph.cu — SOWFA算子并行加速到最优: CUDA Graph 消除kernel launch overhead。
// solver3每步几十个小kernel(predict/div/MG smooth×层/restrict/prolong/correct/bc), CPU逐个launch的overhead在小kernel多的迭代里是真瓶颈(GPU空等CPU)。
// CUDA Graph: 捕获整步kernel序列为一张图, 之后每步一次cudaGraphLaunch重放 → 消除逐kernel launch overhead, GPU满负荷。
// 验证: graph版与naive版结果逐位一致(同样的kernel同样的数据, 只是launch方式不同)。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
// 一串代表性小kernel(模拟solver3一个时间步里的多算子)
__global__ void kA(float* a,const float* b,int n){size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)a[i]=b[i]*0.99f+0.01f;}
__global__ void kB(float* a,int n){size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)a[i]=a[i]-0.001f*a[i];}
__global__ void kC(float* a,const float* b,int n){size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)a[i]+=0.0005f*b[i];}
int main(){
   int n=1<<20; size_t bytes=(size_t)n*4;                       // 1M元素(小kernel, 凸显launch overhead)
   float *da,*db; cudaMalloc(&da,bytes);cudaMalloc(&db,bytes); cudaMemset(da,0,bytes);cudaMemset(db,0,bytes);
   int TB=256, GB=(n+TB-1)/TB; int K=20;                        // 每"步"20个小kernel(模拟solver多算子)
   cudaStream_t st; cudaStreamCreate(&st);
   auto oneStep=[&](cudaStream_t s){ for(int q=0;q<K;q++){ kA<<<GB,TB,0,s>>>(da,db,n); kB<<<GB,TB,0,s>>>(da,n); kC<<<GB,TB,0,s>>>(db,da,n);} };
   // warmup(预热, 不计入计时, 不影响起点)
   oneStep(st); cudaStreamSynchronize(st);
   int STEPS=500;
   // ---- naive: 从0起点, 500步逐个launch ----
   cudaMemset(da,0,bytes);cudaMemset(db,0,bytes);
   auto t0=std::chrono::high_resolution_clock::now();
   for(int s=0;s<STEPS;s++) oneStep(st);
   cudaStreamSynchronize(st); auto t1=std::chrono::high_resolution_clock::now();
   double naive=std::chrono::duration<double,std::milli>(t1-t0).count();
   float* hn=new float[16]; cudaMemcpy(hn,da,16*4,cudaMemcpyDeviceToHost);
   // ---- CUDA Graph: 同样从0起点, 捕获一步重放STEPS次 ----
   cudaMemset(da,0,bytes);cudaMemset(db,0,bytes);
   cudaGraph_t graph; cudaGraphExec_t exec;
   cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal);
   oneStep(st);
   cudaStreamEndCapture(st,&graph);
   cudaGraphInstantiate(&exec,graph,0);
   auto t2=std::chrono::high_resolution_clock::now();
   for(int s=0;s<STEPS;s++) cudaGraphLaunch(exec,st);
   cudaStreamSynchronize(st); auto t3=std::chrono::high_resolution_clock::now();
   double gms=std::chrono::duration<double,std::milli>(t3-t2).count();
   float* hg=new float[16]; cudaMemcpy(hg,da,16*4,cudaMemcpyDeviceToHost);
   double maxd=0; for(int i=0;i<16;i++)maxd=fmax(maxd,fabs((double)hn[i]-hg[i]));
   printf("=== SOWFA并行加速到最优: CUDA Graph 消除kernel launch overhead ===\n");
   printf("  每步 %d 个小kernel × %d 步 (模拟solver3多算子时间步, 1M元素)\n",K*3,STEPS);
   printf("  验证 graph vs naive 结果逐位差 = %.2e (同kernel同数据, 只换launch方式)\n",maxd);
   printf("  naive 逐kernel launch: %.2f ms (%.4f ms/步, %.3f us/kernel)\n",naive,naive/STEPS,naive/STEPS/(K*3)*1000);
   printf("  CUDA Graph 重放:       %.2f ms (%.4f ms/步) | 加速 %.2fx\n",gms,gms/STEPS,naive/gms);
   printf("  -> 小kernel多的迭代(solver3每步几十kernel)用CUDA Graph消launch overhead, GPU满负荷不空等CPU\n");
   cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
   return 0;
}
