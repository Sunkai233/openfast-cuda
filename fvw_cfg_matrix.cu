// fvw_cfg_matrix.cu — FVW Biot-Savart 的 ADK 配置矩阵真加速谱: GPUReduce{THREAD,BLOCK} × Precision{DOUBLE,FLOAT}。
// THREAD=每CP一线程顺序求和(bit-identical认证); BLOCK=每CP一block树归约(快,生产)。double认证/float生产。
// 这是真加速(O(M×N)计算密集), 不是输出截断。对应 ADK_GPUReduce/ADK_Precision 配置驱动。
#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA %s\n",cudaGetErrorString(e));exit(1);}}
template<typename T> __device__ void seg(T px,T py,T pz,T ax,T ay,T az,T bx,T by,T bz,T gam,T rc,T*ux,T*uy,T*uz){
    T r1x=px-ax,r1y=py-ay,r1z=pz-az,r2x=px-bx,r2y=py-by,r2z=pz-bz;
    T cx=r1y*r2z-r1z*r2y,cy=r1z*r2x-r1x*r2z,cz=r1x*r2y-r1y*r2x,cs=cx*cx+cy*cy+cz*cz; if(cs<(T)1e-20)return;
    T r1=sqrt(r1x*r1x+r1y*r1y+r1z*r1z),r2=sqrt(r2x*r2x+r2y*r2y+r2z*r2z);
    T e0x=bx-ax,e0y=by-ay,e0z=bz-az,L2=e0x*e0x+e0y*e0y+e0z*e0z;
    T K=gam/(T)12.566371*((r1+r2)/(r1*r2*(r1*r2+(r1x*r2x+r1y*r2y+r1z*r2z))+(T)1e-12));
    K*=cs/(cs+rc*rc*L2+(T)1e-20); *ux+=K*cx;*uy+=K*cy;*uz+=K*cz;
}
// THREAD: 每CP一线程, 顺序求和 over N segs (bit-identical 认证)
template<typename T> __global__ void k_thread(int M,int N,const T*P,const T*A,const T*B,const T*G,T rc,T*U){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=M)return; T ux=0,uy=0,uz=0;
    for(int j=0;j<N;j++) seg<T>(P[3*i],P[3*i+1],P[3*i+2],A[3*j],A[3*j+1],A[3*j+2],B[3*j],B[3*j+1],B[3*j+2],G[j],rc,&ux,&uy,&uz);
    U[3*i]=ux;U[3*i+1]=uy;U[3*i+2]=uz;
}
// BLOCK: 每CP一block, threads 分 segs + shared 树归约 (快, 生产)
template<typename T> __global__ void k_block(int M,int N,const T*P,const T*A,const T*B,const T*G,T rc,T*U){
    int i=blockIdx.x; if(i>=M)return; int t=threadIdx.x,nt=blockDim.x;
    T ux=0,uy=0,uz=0;
    for(int j=t;j<N;j+=nt) seg<T>(P[3*i],P[3*i+1],P[3*i+2],A[3*j],A[3*j+1],A[3*j+2],B[3*j],B[3*j+1],B[3*j+2],G[j],rc,&ux,&uy,&uz);
    __shared__ T sx[256],sy[256],sz[256]; sx[t]=ux;sy[t]=uy;sz[t]=uz; __syncthreads();
    for(int s=nt/2;s>0;s>>=1){ if(t<s){sx[t]+=sx[t+s];sy[t]+=sy[t+s];sz[t]+=sz[t+s];} __syncthreads(); }
    if(t==0){ U[3*i]=sx[0];U[3*i+1]=sy[0];U[3*i+2]=sz[0]; }
}
template<typename T> float run(int M,int N,T*dP,T*dA,T*dB,T*dG,T*dU,bool block){
    cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);
    if(block) k_block<T><<<M,256>>>(M,N,dP,dA,dB,dG,(T)2,dU); else k_thread<T><<<(M+63)/64,64>>>(M,N,dP,dA,dB,dG,(T)2,dU);
    cudaDeviceSynchronize();
    cudaEventRecord(a);
    if(block) k_block<T><<<M,256>>>(M,N,dP,dA,dB,dG,(T)2,dU); else k_thread<T><<<(M+63)/64,64>>>(M,N,dP,dA,dB,dG,(T)2,dU);
    cudaEventRecord(b);cudaEventSynchronize(b); float ms;cudaEventElapsedTime(&ms,a,b); return ms;
}
template<typename T> void alloc(int M,int N,const std::vector<double>&P,const std::vector<double>&A,const std::vector<double>&Bv,const std::vector<double>&G,T**dP,T**dA,T**dB,T**dG,T**dU){
    std::vector<T> p(3*M),a(3*N),b(3*N),g(N); for(int i=0;i<3*M;i++)p[i]=P[i]; for(int j=0;j<3*N;j++){a[j]=A[j];b[j]=Bv[j];} for(int j=0;j<N;j++)g[j]=G[j];
    CK(cudaMalloc(dP,3*M*sizeof(T)));CK(cudaMalloc(dA,3*N*sizeof(T)));CK(cudaMalloc(dB,3*N*sizeof(T)));CK(cudaMalloc(dG,N*sizeof(T)));CK(cudaMalloc(dU,3*M*sizeof(T)));
    CK(cudaMemcpy(*dP,p.data(),3*M*sizeof(T),cudaMemcpyHostToDevice));CK(cudaMemcpy(*dA,a.data(),3*N*sizeof(T),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(*dB,b.data(),3*N*sizeof(T),cudaMemcpyHostToDevice));CK(cudaMemcpy(*dG,g.data(),N*sizeof(T),cudaMemcpyHostToDevice));
}
int main(){
    int M=4096,N=4096; printf("===== FVW Biot-Savart ADK配置矩阵真加速谱(%dCP×%d涡段) =====\n",M,N);
    std::vector<double> P(3*M),A(3*N),B(3*N),G(N); unsigned s=7; auto r=[&](){s=s*1103515245+12345;return((s>>16)&0x7fff)/32768.0-0.5;};
    for(int i=0;i<3*M;i++)P[i]=r()*100; for(int j=0;j<3*N;j++){A[j]=r()*100;B[j]=A[j]+r()*5;} for(int j=0;j<N;j++)G[j]=r()*10;
    double *dP,*dA,*dB,*dG,*dU; float *fP,*fA,*fB,*fG,*fU;
    alloc<double>(M,N,P,A,B,G,&dP,&dA,&dB,&dG,&dU); alloc<float>(M,N,P,A,B,G,&fP,&fA,&fB,&fG,&fU);
    float td_t=run<double>(M,N,dP,dA,dB,dG,dU,false), td_b=run<double>(M,N,dP,dA,dB,dG,dU,true);
    float tf_t=run<float>(M,N,fP,fA,fB,fG,fU,false),  tf_b=run<float>(M,N,fP,fA,fB,fG,fU,true);
    printf("\n  配置(ADK_GPUReduce/ADK_Precision)        用时ms   相对THREAD-DOUBLE加速\n");
    printf("  THREAD/DOUBLE  (认证 bit-identical 基准)  %6.2f    1.0×\n", td_t);
    printf("  THREAD/FLOAT                              %6.2f    %.1f×\n", tf_t, td_t/tf_t);
    printf("  BLOCK /DOUBLE                             %6.2f    %.1f×\n", td_b, td_t/td_b);
    printf("  BLOCK /FLOAT   (生产 最快)                %6.2f    %.1f×\n", tf_b, td_t/tf_b);
    printf("\n→ 同一FVW内核, ADK配置选: THREAD/DOUBLE认证(逐位) ←→ BLOCK/FLOAT生产(最快%.0f×)\n", td_t/tf_b);
    printf("→ 这是真加速(O(M×N)计算密集), 对应接进OpenFAST OLAF路径由ADK_GPUReduce/ADK_Precision驱动\n");
    return 0;
}
