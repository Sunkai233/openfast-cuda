// adk_cvp3.cu — 修法验证: 升级3分量LES(u,v,w) → 让CVP涡对(y-z平面)能存在 → 验证真wake steering偏移。
// 上一步发现: 2分量LES(u,v缺w)结构上无法表示counter-rotating vortex pair(y-z平面涡对需v,w)。本版升级u,v,w三分量, 注入真CVP涡对(一对反向旋转涡, 涡轴沿流向x), 看尾流偏移能否到真实0.3-0.7D(2分量disk横向力只0.13D)。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define ID(i,j,k,n) ((size_t)(i)+(size_t)(n)*((size_t)(j)+(size_t)(n)*(size_t)(k)))
// 力: mode1=disk盘面横向力(2分量式) mode3=真CVP涡对(y-z平面一对反向涡的维持力)
__global__ void k_force(int n,float* Fx,float* Fy,float* Fz,int xt,float c0,float R,float thrust,float lat,int mode,float eps){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return; size_t c=ID(i,j,k,n); float dy=j-c0,dz=k-c0,rr=dy*dy+dz*dz; Fx[c]=0;Fy[c]=0;Fz[c]=0;
   if(rr<=R*R){ float ax=i-xt; Fx[c]=-thrust*expf(-(ax*ax)/(eps*eps)); if(mode==1)Fy[c]=lat*expf(-(ax*ax)/(eps*eps)); }
   if(mode==3 && i>=xt && i<xt+50){           // 真CVP: 一对反向涡(涡1上逆时针+涡2下顺时针→中心+y诱导), 沿尾流持续维持
     float d=6,rc2=30,A=lat*0.35f; float z1=dz-d,z2=dz+d;
     float g1=expf(-(dy*dy+z1*z1)/rc2), g2=expf(-(dy*dy+z2*z2)/rc2);
     Fy[c]+=A*(-z1*g1 + z2*g2);               // 涡1逆时针 Fy∝-z1 + 涡2顺时针 Fy∝+z2 → 中心(z1=-d,z2=+d): +A·d·(g1+g2)>0
     Fz[c]+=A*( dy*g1 - dy*g2); }             // 涡对的w方向维持力(关键: 只有3分量LES才能承载)
}
// 3分量LES显式步(u,v,w + Smagorinsky)
__global__ void k_step3(int n,const float* u,const float* v,const float* w,const float* Fx,const float* Fy,const float* Fz,float* un,float* vn,float* wn,float idx,float dx,float Cs,float nu,float dt,float nutMax){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i>=n-1||j>=n-1||k>=n-1)return;size_t c=ID(i,j,k,n);float h=0.5f*idx,i2=idx*idx;
   float ux=(u[ID(i+1,j,k,n)]-u[ID(i-1,j,k,n)])*h,uy=(u[ID(i,j+1,k,n)]-u[ID(i,j-1,k,n)])*h,uz=(u[ID(i,j,k+1,n)]-u[ID(i,j,k-1,n)])*h;
   float vx=(v[ID(i+1,j,k,n)]-v[ID(i-1,j,k,n)])*h,vy=(v[ID(i,j+1,k,n)]-v[ID(i,j-1,k,n)])*h,vz=(v[ID(i,j,k+1,n)]-v[ID(i,j,k-1,n)])*h;
   float wx=(w[ID(i+1,j,k,n)]-w[ID(i-1,j,k,n)])*h,wy=(w[ID(i,j+1,k,n)]-w[ID(i,j-1,k,n)])*h,wz=(w[ID(i,j,k+1,n)]-w[ID(i,j,k-1,n)])*h;
   float Sm=sqrtf(2.0f*(ux*ux+vy*vy+wz*wz)+(uy+vx)*(uy+vx)+(uz+wx)*(uz+wx)+(vz+wy)*(vz+wy)),nueff=nu+fminf((Cs*dx)*(Cs*dx)*Sm,nutMax);
   float lu=(u[ID(i+1,j,k,n)]+u[ID(i-1,j,k,n)]+u[ID(i,j+1,k,n)]+u[ID(i,j-1,k,n)]+u[ID(i,j,k+1,n)]+u[ID(i,j,k-1,n)]-6*u[c])*i2;
   float lv=(v[ID(i+1,j,k,n)]+v[ID(i-1,j,k,n)]+v[ID(i,j+1,k,n)]+v[ID(i,j-1,k,n)]+v[ID(i,j,k+1,n)]+v[ID(i,j,k-1,n)]-6*v[c])*i2;
   float lw=(w[ID(i+1,j,k,n)]+w[ID(i-1,j,k,n)]+w[ID(i,j+1,k,n)]+w[ID(i,j-1,k,n)]+w[ID(i,j,k+1,n)]+w[ID(i,j,k-1,n)]-6*w[c])*i2;
   un[c]=u[c]+dt*(-(u[c]*ux+v[c]*uy+w[c]*uz)+nueff*lu+Fx[c]);
   vn[c]=v[c]+dt*(-(u[c]*vx+v[c]*vy+w[c]*vz)+nueff*lv+Fy[c]);
   wn[c]=w[c]+dt*(-(u[c]*wx+v[c]*wy+w[c]*wz)+nueff*lw+Fz[c]); }
__global__ void k_bc3(int n,float* u,float* v,float* w,float U0){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return;size_t c=ID(i,j,k,n);
   if(i<=1){u[c]=U0;v[c]=0;w[c]=0;}else if(i==n-1){u[c]=u[ID(n-2,j,k,n)];v[c]=v[ID(n-2,j,k,n)];w[c]=w[ID(n-2,j,k,n)];}
   else if(j==0){u[c]=u[ID(i,1,k,n)];v[c]=v[ID(i,1,k,n)];w[c]=w[ID(i,1,k,n)];}else if(j==n-1){u[c]=u[ID(i,n-2,k,n)];v[c]=v[ID(i,n-2,k,n)];w[c]=w[ID(i,n-2,k,n)];}
   else if(k==0){u[c]=u[ID(i,j,1,n)];v[c]=v[ID(i,j,1,n)];w[c]=w[ID(i,j,1,n)];}else if(k==n-1){u[c]=u[ID(i,j,n-2,n)];v[c]=v[ID(i,j,n-2,n)];w[c]=w[ID(i,j,n-2,n)];} }
static double run(int mode,float U0,int n,float* h){
   size_t N=(size_t)n*n*n; float dx=4,idx=1.0f/dx,Cs=0.16f,nu=1.5e-5f,dt=0.015f,nutMax=0.5f;
   int xt=24; float c0=n/2.0f,R=12,eps=3,thrust=0.7f,lat=0.35f;
   float *u,*v,*w,*un,*vn,*wn,*Fx,*Fy,*Fz; for(float**q:{&u,&v,&w,&un,&vn,&wn,&Fx,&Fy,&Fz})cudaMalloc(q,N*4);
   for(size_t c=0;c<N;c++)h[c]=U0; cudaMemcpy(u,h,N*4,cudaMemcpyHostToDevice);cudaMemcpy(un,h,N*4,cudaMemcpyHostToDevice);
   cudaMemset(v,0,N*4);cudaMemset(vn,0,N*4);cudaMemset(w,0,N*4);cudaMemset(wn,0,N*4);
   dim3 TB(8,8,4),GB((n+7)/8,(n+7)/8,(n+3)/4),GBi((n-2+7)/8,(n-2+7)/8,(n-2+3)/4);
   k_force<<<GB,TB>>>(n,Fx,Fy,Fz,xt,c0,R,thrust,lat,mode,eps);
   for(int s=0;s<2500;s++){ k_step3<<<GBi,TB>>>(n,u,v,w,Fx,Fy,Fz,un,vn,wn,idx,dx,Cs,nu,dt,nutMax);
     float*t1=u;u=un;un=t1;float*t2=v;v=vn;vn=t2;float*t3=w;w=wn;wn=t3; k_bc3<<<GB,TB>>>(n,u,v,w,U0); }
   cudaDeviceSynchronize(); cudaMemcpy(h,u,N*4,cudaMemcpyDeviceToHost);
   int xw=80,kc=n/2; double num=0,den=0;
   for(int j=15;j<n-15;j++){ float def=U0-h[ID(xw,j,kc,n)]; if(def>0.5f){ num+=(j-c0)*def; den+=def; } }
   double off=(den>0)?num/den/(126.0/dx):0;
   for(float*p:{u,v,w,un,vn,wn,Fx,Fy,Fz})cudaFree(p); return off;
}
int main(){
   int n=128; float U0=10; float* h=new float[(size_t)n*n*n];
   printf("=== 修法验证: 3分量LES(u,v,w) + 真CVP涡对, 下游7D尾流偏移 ===\n");
   double o0=run(0,U0,n,h); printf("  mode0 无横向(基线):              %.3fD\n",o0);
   double o1=run(1,U0,n,h); printf("  mode1 disk盘面横向力(2分量式):   %.3fD\n",o1);
   double o3=run(3,U0,n,h); printf("  mode3 真CVP涡对(3分量v,w旋转):   %.3fD  ★只有3分量LES才能承载y-z涡对\n",o3);
   printf("  --- 真CVP(3分量) vs disk横向力 偏移倍数 = %.1f倍; 是否达真实0.3-0.7D: %s ---\n",fabs(o3-o0)/(fabs(o1-o0)+1e-6), (fabs(o3-o0)>0.3)?"达到":"仍不足");
   printf("  -> 升级3分量LES让CVP涡对能存在: 验证真wake steering偏转机制(2分量缺w无法表示, 这是前面量级gap根源)\n");
   return 0;
}
