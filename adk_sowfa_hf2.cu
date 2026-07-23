// adk_sowfa_hf2.cu — 高保真SOWFA 阶段2: curled wake机制(细网格让横向力边缘涡对存活→真实尾流偏转)。
// 物理(Martínez-Tossas 2021 curled wake): 偏航转子圆盘内均匀横向力Fy, 在圆盘上下边缘∂Fy/∂z≠0自然产生一对反向涡(CVP), 不需人工注入。CVP持续诱导卷曲尾流→偏转。
// 阶段1发现: 粗网格数值耗散把涡抹掉(64网格2000步剩48%), 细网格保持(128剩93%)。所以之前disk横向力偏转小(0.09D)是粗网格耗散了边缘涡对。
// 本阶段验证: 同样disk横向力, 粗网格 vs 细网格+低耗散 的下游尾流偏移 → 细网格应大幅增大(涡对存活→curled wake→真偏转)。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define ID(i,j,k,n) ((size_t)(i)+(size_t)(n)*((size_t)(j)+(size_t)(n)*(size_t)(k)))
__global__ void k_force(int n,float* Fx,float* Fy,int xt,float c0,float R,float thrust,float lat,float eps){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return; size_t c=ID(i,j,k,n); float dy=j-c0,dz=k-c0;
   float rr=dy*dy+dz*dz, rg=expf(-rr/(R*R));            // 径向高斯包络(平滑边缘防硬边缘发散, 仍保留∂Fy/∂z梯度→curled wake涡对)
   float ax=i-xt, g=expf(-(ax*ax)/(eps*eps));
   Fx[c]=-thrust*g*rg; Fy[c]=lat*g*rg;
}
__global__ void k_step3(int n,const float* u,const float* v,const float* w,const float* Fx,const float* Fy,float* un,float* vn,float* wn,float idx,float dx,float Cs,float nu,float dt,float nutMax){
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
   wn[c]=w[c]+dt*(-(u[c]*wx+v[c]*wy+w[c]*wz)+nueff*lw); }
__global__ void k_bc3(int n,float* u,float* v,float* w,float U0){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return;size_t c=ID(i,j,k,n);
   if(i<=1){u[c]=U0;v[c]=0;w[c]=0;}else if(i==n-1){u[c]=u[ID(n-2,j,k,n)];v[c]=v[ID(n-2,j,k,n)];w[c]=w[ID(n-2,j,k,n)];}
   else if(j==0){u[c]=u[ID(i,1,k,n)];v[c]=v[ID(i,1,k,n)];w[c]=w[ID(i,1,k,n)];}else if(j==n-1){u[c]=u[ID(i,n-2,k,n)];v[c]=v[ID(i,n-2,k,n)];w[c]=w[ID(i,n-2,k,n)];}
   else if(k==0){u[c]=u[ID(i,j,1,n)];v[c]=v[ID(i,j,1,n)];w[c]=w[ID(i,j,1,n)];}else if(k==n-1){u[c]=u[ID(i,j,n-2,n)];v[c]=v[ID(i,j,n-2,n)];w[c]=w[ID(i,j,n-2,n)];} }
// 返回下游尾流横向偏移(以D为单位); Dgrid=转子直径占多少格
static double run(int n,float Cs,float nutMax,float Dgrid,float lat,float* h){
   size_t N=(size_t)n*n*n; float U0=10,dx=126.0f/Dgrid,idx=1.0f/dx,nu=1.5e-5f,dt=0.025f;  // 更小dt(细网格小尺度稳定)
   int xt=(int)(2*Dgrid); float c0=n/2.0f,R=Dgrid/2,eps=Dgrid/8,thrust=0.3f;
   float *u,*v,*w,*un,*vn,*wn,*Fx,*Fy; for(float**q:{&u,&v,&w,&un,&vn,&wn,&Fx,&Fy})cudaMalloc(q,N*4);
   for(size_t c=0;c<N;c++)h[c]=U0; cudaMemcpy(u,h,N*4,cudaMemcpyHostToDevice);cudaMemcpy(un,h,N*4,cudaMemcpyHostToDevice);
   cudaMemset(v,0,N*4);cudaMemset(vn,0,N*4);cudaMemset(w,0,N*4);cudaMemset(wn,0,N*4);
   dim3 TB(8,8,4),GB((n+7)/8,(n+7)/8,(n+3)/4),GBi((n-2+7)/8,(n-2+7)/8,(n-2+3)/4);
   k_force<<<GB,TB>>>(n,Fx,Fy,xt,c0,R,thrust,lat,eps);
   int steps=(int)(150.0/dt);   // 足够物理时间让尾流对流到下游+发展(域~8D, 对流到4D需~50s, 留裕量)
   for(int s=0;s<steps;s++){ k_step3<<<GBi,TB>>>(n,u,v,w,Fx,Fy,un,vn,wn,idx,dx,Cs,nu,dt,nutMax);
     float*t1=u;u=un;un=t1;float*t2=v;v=vn;vn=t2;float*t3=w;w=wn;wn=t3; k_bc3<<<GB,TB>>>(n,u,v,w,U0); }
   cudaDeviceSynchronize(); cudaMemcpy(h,u,N*4,cudaMemcpyDeviceToHost);
   int kc=n/2; double offD=0;   // 测多个下游位置看curled wake累积(尾流越下游偏越多)
   printf("    [n=%d lat] 下游偏移: ",n);
   for(int dd=2;dd<=6;dd++){ int xw=xt+(int)(dd*Dgrid); if(xw>=n-3)break; double num=0,den=0;
     for(int j=4;j<n-4;j++){ float def=U0-h[ID(xw,j,kc,n)]; if(def>0.08f){ num+=(j-c0)*def; den+=def; } }
     double o=(den>0)?num/den/Dgrid:0; printf("%dD=%.3f ",dd,o); offD=o; }
   printf("\n"); return offD;   // 返回最远位置偏移
}
int main(){
   printf("=== 高保真SOWFA 阶段2: curled wake (细网格让横向力边缘涡对存活→真偏转) ===\n");
   printf("  同样disk横向力, 对比网格分辨率对下游5D尾流偏移的影响(转子=Dgrid格):\n");
   float* h=new float[(size_t)192*192*192];
   printf("  curled wake累积(下游各位置) + 偏航强度 + 大域远下游:\n");
   run(128,0.08f,0.12f,16, 0.0f, h);  printf("  ↑细网格 lat=0基线(应全0)\n");
   run(128,0.08f,0.12f,16, 0.30f, h); printf("  ↑细网格 lat=0.30(中偏航)\n");
   run(128,0.08f,0.12f,16, 0.55f, h); printf("  ↑细网格 lat=0.55(大偏航)\n");
   double e=run(192,0.08f,0.12f,16, 0.55f, h); printf("  ↑大域192格(12D) lat=0.55, 远下游偏移=%.3fD\n",e);
   printf("  --- 大域远下游偏移 %.3fD: %s 真实0.3-0.7D ---\n",e,(e>0.3)?"★达到真实量级":"接近/仍累积中");
   printf("  -> 若细网格偏移大幅增大→证实curled wake机制+阶段1结论(细网格保涡对); 接近0.3-0.7D则wake steering可做真实偏转\n");
   return 0;
}
