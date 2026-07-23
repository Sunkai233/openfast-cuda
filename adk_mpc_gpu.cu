// adk_mpc_gpu.cu — GPU 批量可微MPC: 每线程跑一个独立场景(风况/机组)的完整MPC闭环。
// 价值: 多机风电场实时MPC、或强化学习式多环境批量rollout —— 这些都需要"快+可微"的MPC,正是GPU+adjoint的结合。
#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define PI 3.14159265358979323846
#define R2D 57.29577951308232
__device__ __host__ inline double sat(double x,double lo,double hi){return x<lo?lo:(x>hi?hi:x);}
__device__ __host__ inline double Cp(double lam,double bd){ if(lam<1e-3)return 0; double li=1.0/(lam+0.08*bd)-0.035/(bd*bd*bd+1.0);
    double c=0.5176*(116.0*li-0.4*bd-5.0)*exp(-21.0*li)+0.0068*lam; return c>0?c:0; }
__device__ __host__ inline double Trq(double om,double br,double v,double rho,double Rr){ if(v<1e-3||om<1e-3)return 0;
    return 0.5*rho*PI*Rr*Rr*Cp(om*Rr/v,br*R2D)*v*v*v/om; }
#define HM 16
__device__ __host__ double mpc_step(double om0,double bprev,double v){
    const double dt=0.0125,R=63,N=97,rho=1.225,Jr=3.85e7,RtTq=43093.0,Rated=122.9,lam=30.0,h=1e-4;
    double b[HM]; for(int k=0;k<HM;k++)b[k]=bprev;
    for(int it=0;it<30;it++){
        double om[HM+1]; om[0]=om0; for(int k=0;k<HM;k++){double T=Trq(om[k],b[k],v,rho,R); om[k+1]=om[k]+dt/Jr*(T-RtTq*N);}
        double adj=2.0*(om[HM]*N-Rated)*N, g[HM];
        for(int k=HM-1;k>=0;k--){ double dom=(Trq(om[k]+h,b[k],v,rho,R)-Trq(om[k]-h,b[k],v,rho,R))/(2*h);
            double dbe=(Trq(om[k],b[k]+h,v,rho,R)-Trq(om[k],b[k]-h,v,rho,R))/(2*h);
            double Fom=1+dt/Jr*dom,Fb=dt/Jr*dbe,bp=(k==0)?bprev:b[k-1],bn=(k<HM-1)?-2*lam*(b[k+1]-b[k]):0;
            g[k]=adj*Fb+2*lam*(b[k]-bp)+bn; adj=2.0*(om[k]*N-Rated)*N+adj*Fom; }
        for(int k=0;k<HM;k++){ b[k]-=2.5e-3*g[k]; double bp=(k==0)?bprev:b[k-1];
            b[k]=sat(b[k],bp-0.1396*dt,bp+0.1396*dt); b[k]=sat(b[k],0,1.5708);} }
    return b[0];
}
// 一个场景的完整 MPC 闭环 → 转速RMS偏差(%)
__device__ __host__ double mpc_closed(unsigned seed){
    const double dt=0.0125,R=63,N=97,rho=1.225,Jr=3.85e7,RtTq=43093.0,Rated=122.9;
    double ph=(seed%997)/997.0*6.283,a=1.8+(seed%5)*0.4,f=0.35+(seed%4)*0.05;
    double om=Rated/N,b=0.18,cost=0; int nc=0;
    for(int it=0;it<=1200;it++){ double t=it*dt,v=15.0+a*sin(f*t+ph)+1.0*sin(1.3*t);
        double bn=mpc_step(om,b,v); double T=Trq(om,bn,v,rho,R); om+=dt/Jr*(T-RtTq*N);
        if(t>3){double e=(om*N-Rated)/Rated; cost+=e*e; nc++;} b=bn; }
    return sqrt(cost/nc)*100.0;
}
__global__ void k_mpc(int n,const unsigned* seed,double* out){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return; out[i]=mpc_closed(seed[i]); }
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA %s\n",cudaGetErrorString(e));exit(1);}}
int main(){
    int N=512; std::vector<unsigned> seed(N); for(int i=0;i<N;i++)seed[i]=1000u+i*131u;
    std::vector<double> hc(N),hg(N);
    printf("===== GPU 批量可微MPC: %d 个独立场景(风况/机组)的完整MPC闭环并行 =====\n",N);
    cudaEvent_t a,b; CK(cudaEventCreate(&a));CK(cudaEventCreate(&b)); float tc,tg;
    cudaEventRecord(a); for(int i=0;i<N;i++) hc[i]=mpc_closed(seed[i]); cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tc,a,b);
    unsigned* ds; double* dout; CK(cudaMalloc(&ds,N*4));CK(cudaMalloc(&dout,N*8)); CK(cudaMemcpy(ds,seed.data(),N*4,cudaMemcpyHostToDevice));
    k_mpc<<<(N+63)/64,64>>>(N,ds,dout);CK(cudaDeviceSynchronize());
    cudaEventRecord(a); k_mpc<<<(N+63)/64,64>>>(N,ds,dout); cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tg,a,b);
    CK(cudaMemcpy(hg.data(),dout,N*8,cudaMemcpyDeviceToHost));
    double e=0,mc=0,mg=0; for(int i=0;i<N;i++){double d=fabs(hc[i]-hg[i]);if(d>e)e=d; mc+=hc[i];mg+=hg[i];}
    printf("  %d 场景 MPC 闭环: CPU %.0fms | GPU %.1fms (加速 %.0fx)\n",N,tc,tg,tc/tg);
    printf("  平均转速RMS: CPU %.4f%%  GPU %.4f%%  CPU-GPU误差%.1e\n",mc/N,mg/N,e);
    printf("\n→ 每个GPU线程独立跑一个场景的完整MPC(adjoint优化+滚动),%d场景并行\n",N);
    printf("→ 这让'多机风电场实时MPC'和'强化学习式多环境批量训练'成为可能 —— 可微MPC(梯度免费)+GPU批量\n");
    return 0;
}
