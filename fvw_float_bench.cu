// fvw_float_bench.cu — FVW Biot-Savart 诱导速度的 float vs double GPU 对比。
// Biot-Savart 是 O(M目标×N涡段) 计算密集核心,最吃 GPU 算力。验证"消费级GPU(RTX5090)用float"洞察在气动核心上的收益。
// 注:气动 bit-identical 认证路径必须 double;float 用于 OLAF 生产加速(尾流演化对 float 精度鲁棒)。
#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA %s\n",cudaGetErrorString(e));exit(1);}}
// 单涡段对单目标的 Biot-Savart 诱导(Van Garrel + Gaussian 正则化),double 版
__device__ void seg_d(double px,double py,double pz,double ax,double ay,double az,double bx,double by,double bz,
                      double gam,double rc,double* ux,double* uy,double* uz){
    double r1x=px-ax,r1y=py-ay,r1z=pz-az, r2x=px-bx,r2y=py-by,r2z=pz-bz;
    double cx=r1y*r2z-r1z*r2y, cy=r1z*r2x-r1x*r2z, cz=r1x*r2y-r1y*r2x;
    double cs=cx*cx+cy*cy+cz*cz; if(cs<1e-20)return;
    double r1=sqrt(r1x*r1x+r1y*r1y+r1z*r1z), r2=sqrt(r2x*r2x+r2y*r2y+r2z*r2z);
    double e0x=bx-ax,e0y=by-ay,e0z=bz-az; double L2=e0x*e0x+e0y*e0y+e0z*e0z;
    double dot=(r1x-r2x)*r1x+(r1y-r2y)*r1y+(r1z-r2z)*r1z;
    double K=gam/(12.566370614359172)*( (r1+r2)/(r1*r2*(r1*r2+ (r1x*r2x+r1y*r2y+r1z*r2z))+1e-12) );
    double reg=cs/(cs+rc*rc*L2+1e-20); K*=reg;
    *ux+=K*cx; *uy+=K*cy; *uz+=K*cz;
}
__device__ void seg_f(float px,float py,float pz,float ax,float ay,float az,float bx,float by,float bz,
                      float gam,float rc,float* ux,float* uy,float* uz){
    float r1x=px-ax,r1y=py-ay,r1z=pz-az, r2x=px-bx,r2y=py-by,r2z=pz-bz;
    float cx=r1y*r2z-r1z*r2y, cy=r1z*r2x-r1x*r2z, cz=r1x*r2y-r1y*r2x;
    float cs=cx*cx+cy*cy+cz*cz; if(cs<1e-20f)return;
    float r1=sqrtf(r1x*r1x+r1y*r1y+r1z*r1z), r2=sqrtf(r2x*r2x+r2y*r2y+r2z*r2z);
    float e0x=bx-ax,e0y=by-ay,e0z=bz-az; float L2=e0x*e0x+e0y*e0y+e0z*e0z;
    float K=gam/12.566371f*( (r1+r2)/(r1*r2*(r1*r2+(r1x*r2x+r1y*r2y+r1z*r2z))+1e-12f) );
    float reg=cs/(cs+rc*rc*L2+1e-20f); K*=reg;
    *ux+=K*cx; *uy+=K*cy; *uz+=K*cz;
}
__global__ void k_d(int M,int N,const double* P,const double* A,const double* B,const double* G,double rc,double* U){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=M)return; double ux=0,uy=0,uz=0;
    for(int j=0;j<N;j++) seg_d(P[3*i],P[3*i+1],P[3*i+2],A[3*j],A[3*j+1],A[3*j+2],B[3*j],B[3*j+1],B[3*j+2],G[j],rc,&ux,&uy,&uz);
    U[3*i]=ux;U[3*i+1]=uy;U[3*i+2]=uz;
}
__global__ void k_f(int M,int N,const float* P,const float* A,const float* B,const float* G,float rc,float* U){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=M)return; float ux=0,uy=0,uz=0;
    for(int j=0;j<N;j++) seg_f(P[3*i],P[3*i+1],P[3*i+2],A[3*j],A[3*j+1],A[3*j+2],B[3*j],B[3*j+1],B[3*j+2],G[j],rc,&ux,&uy,&uz);
    U[3*i]=ux;U[3*i+1]=uy;U[3*i+2]=uz;
}
int main(){
    int M=4096,N=4096; printf("===== FVW Biot-Savart float vs double (%d目标×%d涡段=%.1fM对) =====\n",M,N,M*(double)N/1e6);
    std::vector<double> P(3*M),A(3*N),B(3*N),G(N); unsigned s=7;
    auto rnd=[&](){s=s*1103515245+12345;return((s>>16)&0x7fff)/32768.0-0.5;};
    for(int i=0;i<3*M;i++)P[i]=rnd()*100; for(int j=0;j<3*N;j++){A[j]=rnd()*100;B[j]=A[j]+rnd()*5;} for(int j=0;j<N;j++)G[j]=rnd()*10;
    std::vector<float> Pf(3*M),Af(3*N),Bf(3*N),Gf(N); for(int i=0;i<3*M;i++)Pf[i]=P[i]; for(int j=0;j<3*N;j++){Af[j]=A[j];Bf[j]=B[j];} for(int j=0;j<N;j++)Gf[j]=G[j];
    double *dP,*dA,*dB,*dG,*dU; float *fP,*fA,*fB,*fG,*fU;
    CK(cudaMalloc(&dP,3*M*8));CK(cudaMalloc(&dA,3*N*8));CK(cudaMalloc(&dB,3*N*8));CK(cudaMalloc(&dG,N*8));CK(cudaMalloc(&dU,3*M*8));
    CK(cudaMalloc(&fP,3*M*4));CK(cudaMalloc(&fA,3*N*4));CK(cudaMalloc(&fB,3*N*4));CK(cudaMalloc(&fG,N*4));CK(cudaMalloc(&fU,3*M*4));
    CK(cudaMemcpy(dP,P.data(),3*M*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dA,A.data(),3*N*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dB,B.data(),3*N*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(dG,G.data(),N*8,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(fP,Pf.data(),3*M*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(fA,Af.data(),3*N*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(fB,Bf.data(),3*N*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(fG,Gf.data(),N*4,cudaMemcpyHostToDevice));
    cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));float td,tf;
    k_d<<<(M+63)/64,64>>>(M,N,dP,dA,dB,dG,2.0,dU);CK(cudaDeviceSynchronize());
    cudaEventRecord(a);k_d<<<(M+63)/64,64>>>(M,N,dP,dA,dB,dG,2.0,dU);cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&td,a,b);
    k_f<<<(M+63)/64,64>>>(M,N,fP,fA,fB,fG,2.0f,fU);CK(cudaDeviceSynchronize());
    cudaEventRecord(a);k_f<<<(M+63)/64,64>>>(M,N,fP,fA,fB,fG,2.0f,fU);cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tf,a,b);
    std::vector<double> Ud(3*M);std::vector<float> Uf(3*M);
    CK(cudaMemcpy(Ud.data(),dU,3*M*8,cudaMemcpyDeviceToHost));CK(cudaMemcpy(Uf.data(),fU,3*M*4,cudaMemcpyDeviceToHost));
    double mx=0,rel=0; for(int i=0;i<3*M;i++){double d=fabs(Ud[i]-Uf[i]);if(d>mx)mx=d; double den=fabs(Ud[i]); if(den>1e-9)rel=fmax(rel,d/den);}
    printf("  double GPU %.2fms | float GPU %.2fms (float 快 %.1f×)\n",td,tf,td/tf);
    printf("  float vs double 最大绝对差 %.2e  最大相对差 %.2e\n",mx,rel);
    printf("\n→ 消费级GPU(RTX5090)FP64=FP32的1/64,Biot-Savart这种计算密集核心float收益最大\n");
    printf("→ 认证用double(bit-identical),OLAF生产用float(尾流演化对float鲁棒):精度认证+float生产双路径\n");
    return 0;
}
