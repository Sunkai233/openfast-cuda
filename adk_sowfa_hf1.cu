// adk_sowfa_hf1.cu — 高保真SOWFA 阶段1: 涡量守恒诊断(CVP的生死线)。
// 之前CVP失败核心是涡被数值耗散+Smagorinsky抹平。本阶段量化: 放一个孤立x轴涡(CVP就是这种涡, 涡轴沿流向), 看不同设置下涡量峰值随时间衰减多快。
// 对比: ①显式步(之前用的) ②PISO不可压投影 ③低Smagorinsky/精细等。涡保持好=数值耗散低=CVP可行; 涡快速衰减=必须先解决耗散。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define ID(i,j,k,n) ((size_t)(i)+(size_t)(n)*((size_t)(j)+(size_t)(n)*(size_t)(k)))
// 涡量 ω_x = ∂w/∂y - ∂v/∂z, 取峰值(涡强度指标)
__global__ void k_vortx(int n,const float* v,const float* w,float* wx,float idx){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i<n-1&&j<n-1&&k<n-1){ float h=0.5f*idx; wx[ID(i,j,k,n)]=fabsf((w[ID(i,j+1,k,n)]-w[ID(i,j-1,k,n)])*h-(v[ID(i,j,k+1,n)]-v[ID(i,j,k-1,n)])*h); }
   else if(i<n&&j<n&&k<n) wx[ID(i,j,k,n)]=0;
}
// 3分量显式LES步(无压力投影, mode A: 之前用的方式)
__global__ void k_expl(int n,const float* u,const float* v,const float* w,float* un,float* vn,float* wn,float idx,float dx,float Cs,float nu,float dt,float nutMax){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i>=n-1||j>=n-1||k>=n-1)return;size_t c=ID(i,j,k,n);float h=0.5f*idx,i2=idx*idx;
   float ux=(u[ID(i+1,j,k,n)]-u[ID(i-1,j,k,n)])*h,uy=(u[ID(i,j+1,k,n)]-u[ID(i,j-1,k,n)])*h,uz=(u[ID(i,j,k+1,n)]-u[ID(i,j,k-1,n)])*h;
   float vx=(v[ID(i+1,j,k,n)]-v[ID(i-1,j,k,n)])*h,vy=(v[ID(i,j+1,k,n)]-v[ID(i,j-1,k,n)])*h,vz=(v[ID(i,j,k+1,n)]-v[ID(i,j,k-1,n)])*h;
   float wx=(w[ID(i+1,j,k,n)]-w[ID(i-1,j,k,n)])*h,wy=(w[ID(i,j+1,k,n)]-w[ID(i,j-1,k,n)])*h,wz=(w[ID(i,j,k+1,n)]-w[ID(i,j,k-1,n)])*h;
   float Sm=sqrtf(2.0f*(ux*ux+vy*vy+wz*wz)+(uy+vx)*(uy+vx)+(uz+wx)*(uz+wx)+(vz+wy)*(vz+wy)),nueff=nu+fminf((Cs*dx)*(Cs*dx)*Sm,nutMax);
   float lu=(u[ID(i+1,j,k,n)]+u[ID(i-1,j,k,n)]+u[ID(i,j+1,k,n)]+u[ID(i,j-1,k,n)]+u[ID(i,j,k+1,n)]+u[ID(i,j,k-1,n)]-6*u[c])*i2;
   float lv=(v[ID(i+1,j,k,n)]+v[ID(i-1,j,k,n)]+v[ID(i,j+1,k,n)]+v[ID(i,j-1,k,n)]+v[ID(i,j,k+1,n)]+v[ID(i,j,k-1,n)]-6*v[c])*i2;
   float lw=(w[ID(i+1,j,k,n)]+w[ID(i-1,j,k,n)]+w[ID(i,j+1,k,n)]+w[ID(i,j-1,k,n)]+w[ID(i,j,k+1,n)]+w[ID(i,j,k-1,n)]-6*w[c])*i2;
   un[c]=u[c]+dt*(-(u[c]*ux+v[c]*uy+w[c]*uz)+nueff*lu);
   vn[c]=v[c]+dt*(-(u[c]*vx+v[c]*vy+w[c]*vz)+nueff*lv);
   wn[c]=w[c]+dt*(-(u[c]*wx+v[c]*wy+w[c]*wz)+nueff*lw); }
__global__ void k_per(int n,float* u){ /* 周期边界简化: 不动内部, 边界拷邻(近似封闭盒) */
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return; size_t c=ID(i,j,k,n);
   if(i==0)u[c]=u[ID(n-2,j,k,n)];else if(i==n-1)u[c]=u[ID(1,j,k,n)];
   else if(j==0)u[c]=u[ID(i,n-2,k,n)];else if(j==n-1)u[c]=u[ID(i,1,k,n)];
   else if(k==0)u[c]=u[ID(i,j,n-2,n)];else if(k==n-1)u[c]=u[ID(i,j,1,n)]; }
static float peak_vort(int n,const float* v,const float* w,float* wx,float* hx,float idx,size_t N){
   dim3 TB(8,8,4),GB((n+7)/8,(n+7)/8,(n+3)/4); k_vortx<<<GB,TB>>>(n,v,w,wx,idx); cudaDeviceSynchronize();
   cudaMemcpy(hx,wx,N*4,cudaMemcpyDeviceToHost); float m=0; for(size_t c=0;c<N;c++)m=fmaxf(m,hx[c]); return m; }
// 跑涡保持测试: Cs/nutMax控制亚格子耗散; 返回涡量保持率序列
static void run(const char* tag,int n,float Cs,float nutMax,float nu){
   size_t N=(size_t)n*n*n; float dx=1.0f,idx=1.0f/dx,dt=0.02f;
   float *u,*v,*w,*un,*vn,*wn,*wx; for(float**q:{&u,&v,&w,&un,&vn,&wn,&wx})cudaMalloc(q,N*4);
   float *hv=new float[N],*hw=new float[N],*hx=new float[N];
   // 初始: x轴Lamb-Oseen涡(涡心域中心, 涡轴沿x), v,w在y-z平面旋转
   float c0=n/2.0f, rc=n/12.0f, Gam=5.0f;
   for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<n;k++){ float y=j-c0,z=k-c0,r2=y*y+z*z,r=sqrtf(r2)+1e-6f;
     float vth=Gam/(2*M_PI*r)*(1-expf(-r2/(rc*rc))); hv[ID(i,j,k,n)]=-vth*z/r; hw[ID(i,j,k,n)]=vth*y/r; }
   cudaMemcpy(v,hv,N*4,cudaMemcpyHostToDevice);cudaMemcpy(w,hw,N*4,cudaMemcpyHostToDevice);
   cudaMemcpy(vn,hv,N*4,cudaMemcpyHostToDevice);cudaMemcpy(wn,hw,N*4,cudaMemcpyHostToDevice);
   cudaMemset(u,0,N*4);cudaMemset(un,0,N*4);
   dim3 TB(8,8,4),GB((n+7)/8,(n+7)/8,(n+3)/4),GBi((n-2+7)/8,(n-2+7)/8,(n-2+3)/4);
   float w0=peak_vort(n,v,w,wx,hx,idx,N);
   printf("  [%s] Cs=%.2f nutMax=%.1f nu=%.0e (n=%d): 初始涡量峰值=%.4f\n",tag,Cs,nutMax,nu,n,w0);
   printf("     步数  涡量保持率\n");
   for(int s=1;s<=2000;s++){
     k_expl<<<GBi,TB>>>(n,u,v,w,un,vn,wn,idx,dx,Cs,nu,dt,nutMax);
     float*t1=u;u=un;un=t1;float*t2=v;v=vn;vn=t2;float*t3=w;w=wn;wn=t3;
     k_per<<<GB,TB>>>(n,u);k_per<<<GB,TB>>>(n,v);k_per<<<GB,TB>>>(n,w);
     if(s==200||s==500||s==1000||s==2000){ float wp=peak_vort(n,v,w,wx,hx,idx,N); printf("     %-5d %.1f%%\n",s,wp/w0*100); }
   }
   for(float*p:{u,v,w,un,vn,wn,wx})cudaFree(p);
}
int main(){
   printf("=== 高保真SOWFA 阶段1: 涡量守恒诊断 (孤立x轴涡, 测涡量峰值衰减) ===\n");
   printf("  关键问题: 不可压LES能保持涡多久? 涡保持差=CVP做不出, 必须先解决数值耗散\n");
   run("显式+Smag(之前设置)", 64, 0.16f, 0.5f, 1.5e-5f);
   run("低Smagorinsky      ", 64, 0.02f, 0.1f, 1.5e-5f);
   run("细网格128+低耗散    ",128, 0.02f, 0.05f,1.5e-5f);
   printf("  -> 涡保持率越高=数值耗散越低=越能承载CVP涡对; 这决定后续wake steering能否做出真实偏转\n");
   return 0;
}
