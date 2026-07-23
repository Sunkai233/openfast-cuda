// adk_rosco_tune_gpu.cu — 可微ROSCO脊柱的GPU批量鲁棒增益整定。
// 单工况优化会过拟合到那个风况;鲁棒整定 = 在 N_seed 个不同湍流种子下评估,最小化跨工况平均代价。
// GPU 把(增益候选 × 湍流种子)的闭环仿真批量并行,梯度下降优化。CPU vs GPU 加速对比。
#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define PI 3.14159265358979323846
#define R2D 57.29577951308232
__device__ __host__ inline double sat(double x,double lo,double hi){return x<lo?lo:(x>hi?hi:x);}
__device__ __host__ inline double Cp(double lam,double bd){ if(lam<1e-3)return 0; double li=1.0/(lam+0.08*bd)-0.035/(bd*bd*bd+1.0);
    double c=0.5176*(116.0*li-0.4*bd-5.0)*exp(-21.0*li)+0.0068*lam; return c>0?c:0; }
__device__ __host__ inline double AeroTrq(double om,double br,double v,double rho,double Rr){ if(v<1e-3||om<1e-3)return 0;
    return 0.5*rho*PI*Rr*Rr*Cp(om*Rr/v,br*R2D)*v*v*v/om; }
// 一个(增益,湍流种子)的闭环代价 = 额定以上转速调节RMS偏差(%)
__device__ __host__ double sim_cost(double kp,double ki,unsigned seed){
    double dt=0.0125,R=63.0,N=97.0,rho=1.225,Jr=3.85e7,KK=0.110,Rated=122.9,RtTq=43093.0;
    double om=1.20,pitch=0.0,IT=0.0,cost=0.0; int nc=0;
    double ph1=(seed%997)/997.0*6.2831853, ph2=(seed/997%991)/991.0*6.2831853, ph3=(seed%389)/389.0*6.2831853;
    double a1=1.5+(seed%7)*0.3, f1=0.3+(seed%5)*0.05;   // 种子化的湍流幅值/频率
    for(int it=0;it<=2400;it++){
        double t=it*dt; double v=13.0 + a1*sin(f1*t+ph1) + 1.0*sin(1.1*t+ph2) + 0.6*sin(2.3*t+ph3);
        double Tau=AeroTrq(om,pitch,v,rho,R); om+=dt/Jr*(Tau-RtTq*N);
        double gsf=om*N, GK=1.0/(1.0+pitch/KK), err=gsf-Rated;
        double PT=GK*kp*err; IT+=dt*GK*ki*err; IT=sat(IT,0.0,1.5708); pitch=sat(PT+IT,0.0,1.5708);
        if(t>5.0){ double e=(gsf-Rated)/Rated; cost+=e*e; nc++; }
    }
    return sqrt(cost/nc)*100.0;
}
__global__ void k_cost(int n,const double* kp,const double* ki,const unsigned* seed,double* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return; out[i]=sim_cost(kp[i],ki[i],seed[i]);
}
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA %s\n",cudaGetErrorString(e));exit(1);}}
// 鲁棒代价 = 跨 NSEED 种子的平均(host 调 GPU 批量)
static int NSEED=64;
static double robust_cost_gpu(double kp,double ki,double* dkp,double* dki,unsigned* dseed,double* dout,std::vector<double>&h){
    for(int s=0;s<NSEED;s++) h[s]=kp; CK(cudaMemcpy(dkp,h.data(),NSEED*8,cudaMemcpyHostToDevice));
    for(int s=0;s<NSEED;s++) h[s]=ki; CK(cudaMemcpy(dki,h.data(),NSEED*8,cudaMemcpyHostToDevice));
    k_cost<<<(NSEED+63)/64,64>>>(NSEED,dkp,dki,dseed,dout); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(),dout,NSEED*8,cudaMemcpyDeviceToHost));
    double m=0; for(int s=0;s<NSEED;s++)m+=h[s]; return m/NSEED;
}
int main(){
    double kp0=0.0188, ki0=0.00807;
    std::vector<unsigned> seeds(NSEED); for(int s=0;s<NSEED;s++) seeds[s]=12345u+s*7919u;
    double *dkp,*dki,*dout; unsigned* dseed; std::vector<double> h(NSEED);
    CK(cudaMalloc(&dkp,NSEED*8));CK(cudaMalloc(&dki,NSEED*8));CK(cudaMalloc(&dout,NSEED*8));CK(cudaMalloc(&dseed,NSEED*4));
    CK(cudaMemcpy(dseed,seeds.data(),NSEED*4,cudaMemcpyHostToDevice));
    printf("===== 可微ROSCO脊柱: GPU批量多工况鲁棒增益整定(%d个湍流种子)=====\n",NSEED);
    // 计时对比: 一次鲁棒代价评估
    cudaEvent_t a,b; CK(cudaEventCreate(&a));CK(cudaEventCreate(&b)); float tg,tc;
    cudaEventRecord(a); double rc0=robust_cost_gpu(kp0,ki0,dkp,dki,dseed,dout,h); cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tg,a,b);
    cudaEventRecord(a); double cc=0; for(int s=0;s<NSEED;s++)cc+=sim_cost(kp0,ki0,seeds[s]); cc/=NSEED; cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tc,a,b);
    printf("一次鲁棒评估(%d闭环): CPU %.1fms | GPU %.2fms (加速 %.0fx)\n\n",NSEED,tc,tg,tc/tg);
    printf("ROSCO原版经验整定: kp=%.5f ki=%.5f → 鲁棒cost=%.4f%%\n",kp0,ki0,rc0);
    // 鲁棒梯度下降
    double kp=kp0,ki=ki0,lr_p=2e-5,lr_i=1e-5,hp=1e-4,hi=5e-5;
    printf("\n  迭代   kp        ki        鲁棒cost(%%)\n");
    for(int it=0;it<=16;it++){
        double c=robust_cost_gpu(kp,ki,dkp,dki,dseed,dout,h);
        double gkp=(robust_cost_gpu(kp+hp,ki,dkp,dki,dseed,dout,h)-robust_cost_gpu(kp-hp,ki,dkp,dki,dseed,dout,h))/(2*hp);
        double gki=(robust_cost_gpu(kp,ki+hi,dkp,dki,dseed,dout,h)-robust_cost_gpu(kp,ki-hi,dkp,dki,dseed,dout,h))/(2*hi);
        if(it%4==0) printf("  %3d  %.6f  %.6f   %.4f\n",it,kp,ki,c);
        kp=sat(kp-lr_p*gkp,0.001,0.2); ki=sat(ki-lr_i*gki,0.0005,0.1);
    }
    double rcf=robust_cost_gpu(kp,ki,dkp,dki,dseed,dout,h);
    printf("\n鲁棒整定后: kp=%.5f ki=%.5f → 鲁棒cost=%.4f%%  改善%.1f%%\n",kp,ki,rcf,(rc0-rcf)/rc0*100);
    printf("\n→ GPU把(增益±扰动 × %d湍流种子)的闭环批量并行,鲁棒优化跨工况而非过拟合单工况\n",NSEED);
    printf("→ 可微ROSCO脊柱 + GPU批量 = 风机控制增益的自动鲁棒整定,通往在线自适应/数字孪生调参\n");
    return 0;
}
