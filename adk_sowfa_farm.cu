// adk_sowfa_farm.cu — SOWFA 旗舰应用: 多机风电场 LES, 速度采样闭环 + 尾流相互作用 + 逐台功率。
// N台风机串列共享一个LES域: 每台动态采样自己disk处入流速度Ui → 推力∝Ui²(闭环) → LES尾流演化 → 下游台站在上游尾流里入流降→功率降。
// 这是SOWFA相对单机/工程模型的核心价值: 风电场级尾流相互作用(下游受上游尾流) + 控制优化空间。GPU让多机大域LES可实时。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define IDX(i,j,k) ((size_t)(i)+nx*((size_t)(j)+ny*(size_t)(k)))
#define NT 3
// 体力源: 各风机disk(x=xt[t], 半径R), 推力幅值CtA[t](闭环更新)
__global__ void k_thrust(int nx,int ny,int nz,float* Fx,const int* xt,const float* CtA,float yc,float zc,float R,float eps){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=nx||j>=ny||k>=nz)return; size_t c=IDX(i,j,k); float dy=j-yc,dz=k-zc,rr=dy*dy+dz*dz; float f=0;
   if(rr<=R*R) for(int t=0;t<NT;t++){ float ax=(float)(i-xt[t]); f+=-CtA[t]*expf(-(ax*ax)/(eps*eps)); }
   Fx[c]=f;
}
__global__ void k_step(int nx,int ny,int nz,const float* u,const float* Fx,float* un,float idx,float dx,float Cs,float nu,float dt,float nutMax){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i>=nx-1||j>=ny-1||k>=nz-1)return; size_t c=IDX(i,j,k); float h=0.5f*idx;
   float dudx=(u[IDX(i+1,j,k)]-u[IDX(i-1,j,k)])*h,dudy=(u[IDX(i,j+1,k)]-u[IDX(i,j-1,k)])*h,dudz=(u[IDX(i,j,k+1)]-u[IDX(i,j,k-1)])*h;
   float Smag=sqrtf(2.0f*dudx*dudx+dudy*dudy+dudz*dudz);
   float nueff=nu+fminf((Cs*dx)*(Cs*dx)*Smag,nutMax);
   float lap=(u[IDX(i+1,j,k)]+u[IDX(i-1,j,k)]+u[IDX(i,j+1,k)]+u[IDX(i,j-1,k)]+u[IDX(i,j,k+1)]+u[IDX(i,j,k-1)]-6.0f*u[c])*idx*idx;
   un[c]=u[c]+dt*(-u[c]*dudx+nueff*lap+Fx[c]);
}
__global__ void k_bc(int nx,int ny,int nz,float* u,float U0){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=nx||j>=ny||k>=nz)return; size_t c=IDX(i,j,k);
   if(i<=1)u[c]=U0; else if(i==nx-1)u[c]=u[IDX(nx-2,j,k)];
   else if(j==0)u[c]=u[IDX(i,1,k)]; else if(j==ny-1)u[c]=u[IDX(i,ny-2,k)];
   else if(k==0)u[c]=u[IDX(i,j,1)]; else if(k==nz-1)u[c]=u[IDX(i,j,nz-2)];
}
int main(){
   int nx=320,ny=96,nz=96; size_t N=(size_t)nx*ny*nz; float U0=8.0f,dx=2.0f,idx=1.0f/dx,Cs=0.16f,nu=1.5e-5f,dt=0.01f,nutMax=0.5f;
   int xt_h[NT]={40,140,240}; float CtA_h[NT]={0.4f,0.4f,0.4f},R=18,eps=3,yc=ny/2.0f,zc=nz/2.0f;
   int *dxt; float *dCtA; cudaMalloc(&dxt,NT*4);cudaMalloc(&dCtA,NT*4); cudaMemcpy(dxt,xt_h,NT*4,cudaMemcpyHostToDevice);
   float *u=new float[N]; for(size_t c=0;c<N;c++)u[c]=U0;
   float *du,*dun,*dF; cudaMalloc(&du,N*4);cudaMalloc(&dun,N*4);cudaMalloc(&dF,N*4);
   cudaMemcpy(du,u,N*4,cudaMemcpyHostToDevice); cudaMemcpy(dun,u,N*4,cudaMemcpyHostToDevice);
   dim3 TB(8,8,4), GB((nx+7)/8,(ny+7)/8,(nz+3)/4), GBi((nx-2+7)/8,(ny-2+7)/8,(nz-2+3)/4);
   int jc=ny/2,kc=nz/2;
   int Nstep=3000; auto t0=std::chrono::high_resolution_clock::now();
   for(int s=0;s<Nstep;s++){
     // 速度采样闭环: 每50步采样各风机disk上游入流Ui, 更新推力∝Ui²
     if(s%50==0){ for(int t=0;t<NT;t++){ float Ui; cudaMemcpy(&Ui,du+IDX(xt_h[t]-12,jc,kc),4,cudaMemcpyDeviceToHost);
        CtA_h[t]=0.4f*(Ui/U0)*(Ui/U0); } cudaMemcpy(dCtA,CtA_h,NT*4,cudaMemcpyHostToDevice);
        k_thrust<<<GB,TB>>>(nx,ny,nz,dF,dxt,dCtA,yc,zc,R,eps); }
     k_step<<<GBi,TB>>>(nx,ny,nz,du,dF,dun,idx,dx,Cs,nu,dt,nutMax);
     float* t=du; du=dun; dun=t; k_bc<<<GB,TB>>>(nx,ny,nz,du,U0);
   }
   cudaDeviceSynchronize(); auto t1=std::chrono::high_resolution_clock::now();
   double ms=std::chrono::duration<double,std::milli>(t1-t0).count(); cudaMemcpy(u,du,N*4,cudaMemcpyDeviceToHost);
   printf("=== SOWFA多机风电场LES: %d台串列 速度采样闭环+尾流相互作用 (%dx%dx%d=%.1fM网格,%d步) ===\n",NT,nx,ny,nz,N/1e6,Nstep);
   printf("  %-6s %-8s %-12s %-12s %-10s\n","风机","x位置","入流Ui/U0","功率Pi/P1","尾流损失");
   float P1=1;
   for(int t=0;t<NT;t++){ int xs=xt_h[t]-12; float Ui=u[IDX(xs,jc,kc)]/U0; float Pi=Ui*Ui*Ui; if(t==0)P1=Pi;
     printf("  T%-5d %-8d %-12.3f %-12.3f %s\n",t+1,xt_h[t],Ui,Pi/P1, t==0?"(上游基准)":(Pi/P1<0.95?"<<受上游尾流":"恢复"));}
   float Ptot=0; for(int t=0;t<NT;t++){ float Ui=u[IDX(xt_h[t]-12,jc,kc)]/U0; Ptot+=Ui*Ui*Ui; }
   printf("  风电场总功率 = %.3f (3台理想无尾流=3.0, 尾流损失%.1f%%)\n",Ptot,(1-Ptot/3.0)*100);
   printf("  GPU性能: %d步 %.0f ms (%.3f ms/步), %.1fM网格大域, 实时 %.0f 步/秒\n",Nstep,ms,ms/Nstep,N/1e6,1000.0/(ms/Nstep));
   printf("  -> SOWFA风电场级价值: 下游受上游尾流入流降→功率降, 速度采样闭环, GPU让多机大域LES可实时\n");
   return 0;
}
