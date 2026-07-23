// adk_sowfa_hfpiso.cu — 高保真SOWFA 阶段2正确核心: 3分量不可压PISO+多重网格 + curled wake横向力。
// 显式步大横向力发散(无压力约束→动量注入致局部速度暴增)。PISO投影: 预测u*→散度→MG解压力Poisson→投影修正(压力调节动量, 强制不可压)→大偏航稳定。
// curled wake横向力(高斯径向)边缘∂Fy/∂z产生涡对; 不可压PISO让涡对在正确压力场下发展→真实尾流偏转。复用solver3验证过的PISO+MG。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define ID(i,j,k,n) ((size_t)(i)+(size_t)(n)*((size_t)(j)+(size_t)(n)*(size_t)(k)))
static dim3 TB(8,8,4); static dim3 GBn(int n){return dim3((n+7)/8,(n+7)/8,(n+3)/4);}
// ---- MG (solver3验证版) ----
__global__ void smooth(float* p,const float* rhs,int n,float h2,int color){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i<n-1&&j<n-1&&k<n-1&&((i+j+k)&1)==color){size_t c=ID(i,j,k,n);
     p[c]=(p[ID(i+1,j,k,n)]+p[ID(i-1,j,k,n)]+p[ID(i,j+1,k,n)]+p[ID(i,j-1,k,n)]+p[ID(i,j,k+1,n)]+p[ID(i,j,k-1,n)]-h2*rhs[c])/6.0f;}}
__global__ void residual(const float* p,const float* rhs,float* r,int n,float ih2){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i<n-1&&j<n-1&&k<n-1){size_t c=ID(i,j,k,n);
     float lap=(p[ID(i+1,j,k,n)]+p[ID(i-1,j,k,n)]+p[ID(i,j+1,k,n)]+p[ID(i,j-1,k,n)]+p[ID(i,j,k+1,n)]+p[ID(i,j,k-1,n)]-6.0f*p[c])*ih2;
     r[c]=rhs[c]-lap;} else if(i<n&&j<n&&k<n)r[ID(i,j,k,n)]=0;}
__global__ void restr(const float* rf,float* rc,int nc){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;int nf=nc*2;
   if(i<nc-1&&j<nc-1&&k<nc-1){int fi=2*i,fj=2*j,fk=2*k;float s=0;for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int d=0;d<2;d++)s+=rf[ID(fi+a,fj+b,fk+d,nf)];rc[ID(i,j,k,nc)]=s*0.125f;}}
__global__ void prolong(const float* pc,float* pf,int nc){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;int nf=nc*2;
   if(i<nc-1&&j<nc-1&&k<nc-1){float v=pc[ID(i,j,k,nc)];int fi=2*i,fj=2*j,fk=2*k;for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int d=0;d<2;d++)pf[ID(fi+a,fj+b,fk+d,nf)]+=v;}}
__global__ void zero(float* p,size_t M){size_t c=blockIdx.x*blockDim.x+threadIdx.x;if(c<M)p[c]=0;}
// ---- PISO 3分量 + curled wake force ----
__global__ void k_force(int n,float* Fx,float* Fy,int xt,float c0,float R,float thrust,float lat,float eps){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return;size_t c=ID(i,j,k,n);float dy=j-c0,dz=k-c0,rg=expf(-(dy*dy+dz*dz)/(R*R)),ax=i-xt,g=expf(-(ax*ax)/(eps*eps));
   Fx[c]=-thrust*g*rg; Fy[c]=lat*g*rg; }
__global__ void k_predict(int n,const float* u,const float* v,const float* w,const float* Fx,const float* Fy,float* us,float* vs,float* ws,float idx,float dx,float Cs,float nu,float dt,float nutMax){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i>=n-1||j>=n-1||k>=n-1)return;size_t c=ID(i,j,k,n);float h=0.5f*idx,i2=idx*idx;
   float ux=(u[ID(i+1,j,k,n)]-u[ID(i-1,j,k,n)])*h,uy=(u[ID(i,j+1,k,n)]-u[ID(i,j-1,k,n)])*h,uz=(u[ID(i,j,k+1,n)]-u[ID(i,j,k-1,n)])*h;
   float vx=(v[ID(i+1,j,k,n)]-v[ID(i-1,j,k,n)])*h,vy=(v[ID(i,j+1,k,n)]-v[ID(i,j-1,k,n)])*h,vz=(v[ID(i,j,k+1,n)]-v[ID(i,j,k-1,n)])*h;
   float wx=(w[ID(i+1,j,k,n)]-w[ID(i-1,j,k,n)])*h,wy=(w[ID(i,j+1,k,n)]-w[ID(i,j-1,k,n)])*h,wz=(w[ID(i,j,k+1,n)]-w[ID(i,j,k-1,n)])*h;
   float Sm=sqrtf(2.0f*(ux*ux+vy*vy+wz*wz)+(uy+vx)*(uy+vx)+(uz+wx)*(uz+wx)+(vz+wy)*(vz+wy)),nueff=nu+fminf((Cs*dx)*(Cs*dx)*Sm,nutMax);
   float lu=(u[ID(i+1,j,k,n)]+u[ID(i-1,j,k,n)]+u[ID(i,j+1,k,n)]+u[ID(i,j-1,k,n)]+u[ID(i,j,k+1,n)]+u[ID(i,j,k-1,n)]-6*u[c])*i2;
   float lv=(v[ID(i+1,j,k,n)]+v[ID(i-1,j,k,n)]+v[ID(i,j+1,k,n)]+v[ID(i,j-1,k,n)]+v[ID(i,j,k+1,n)]+v[ID(i,j,k-1,n)]-6*v[c])*i2;
   float lw=(w[ID(i+1,j,k,n)]+w[ID(i-1,j,k,n)]+w[ID(i,j+1,k,n)]+w[ID(i,j-1,k,n)]+w[ID(i,j,k+1,n)]+w[ID(i,j,k-1,n)]-6*w[c])*i2;
   us[c]=u[c]+dt*(-(u[c]*ux+v[c]*uy+w[c]*uz)+nueff*lu+Fx[c]);
   vs[c]=v[c]+dt*(-(u[c]*vx+v[c]*vy+w[c]*vz)+nueff*lv+Fy[c]);
   ws[c]=w[c]+dt*(-(u[c]*wx+v[c]*wy+w[c]*wz)+nueff*lw); }
__global__ void k_div(int n,const float* us,const float* vs,const float* ws,float* rhs,float idx,float dt){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i>=n-1||j>=n-1||k>=n-1)return;size_t c=ID(i,j,k,n);float h=0.5f*idx;
   rhs[c]=((us[ID(i+1,j,k,n)]-us[ID(i-1,j,k,n)])+(vs[ID(i,j+1,k,n)]-vs[ID(i,j-1,k,n)])+(ws[ID(i,j,k+1,n)]-ws[ID(i,j,k-1,n)]))*h/dt;}
__global__ void k_corr(int n,const float* us,const float* vs,const float* ws,const float* p,float* u,float* v,float* w,float idx,float dt){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i>=n-1||j>=n-1||k>=n-1)return;size_t c=ID(i,j,k,n);float h=0.5f*idx;
   u[c]=us[c]-dt*(p[ID(i+1,j,k,n)]-p[ID(i-1,j,k,n)])*h; v[c]=vs[c]-dt*(p[ID(i,j+1,k,n)]-p[ID(i,j-1,k,n)])*h; w[c]=ws[c]-dt*(p[ID(i,j,k+1,n)]-p[ID(i,j,k-1,n)])*h; }
__global__ void k_bc(int n,float* u,float U0,int comp){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return;size_t c=ID(i,j,k,n);float in=(comp==0)?U0:0.0f;
   if(i<=1)u[c]=in;else if(i==n-1)u[c]=u[ID(n-2,j,k,n)];
   else if(j==0)u[c]=u[ID(i,1,k,n)];else if(j==n-1)u[c]=u[ID(i,n-2,k,n)];else if(k==0)u[c]=u[ID(i,j,1,n)];else if(k==n-1)u[c]=u[ID(i,j,n-2,n)];}
__global__ void k_bcp(int n,float* p){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return;size_t c=ID(i,j,k,n);
   if(i==n-1)p[c]=0;else if(i==0)p[c]=p[ID(1,j,k,n)];
   else if(j==0)p[c]=p[ID(i,1,k,n)];else if(j==n-1)p[c]=p[ID(i,n-2,k,n)];else if(k==0)p[c]=p[ID(i,j,1,n)];else if(k==n-1)p[c]=p[ID(i,j,n-2,n)];}
static double run(int n0,float Dgrid,float lat,float Cs,float nutMax,float* h){
   const int L=4; float U0=10,dx=126.0f/Dgrid,idx=1.0f/dx,dx2=dx*dx,nu=1.5e-5f,dt=0.06f,thr=0.3f; int Pit=20;
   int xt=(int)(2*Dgrid); float c0=n0/2.0f,R=Dgrid/2,eps=Dgrid/8;
   int nn[L]; float h2[L],ih2[L]; for(int l=0;l<L;l++){nn[l]=n0>>l;float hh=dx*(1<<l);h2[l]=hh*hh;ih2[l]=1.0f/h2[l];}
   float *p[L],*rhs[L],*r[L]; for(int l=0;l<L;l++){size_t s=(size_t)nn[l]*nn[l]*nn[l]*4;cudaMalloc(&p[l],s);cudaMalloc(&rhs[l],s);cudaMalloc(&r[l],s);cudaMemset(p[l],0,s);}
   size_t N=(size_t)n0*n0*n0; float *u,*v,*w,*us,*vs,*ws,*Fx,*Fy; for(float**q:{&u,&v,&w,&us,&vs,&ws,&Fx,&Fy})cudaMalloc(q,N*4);
   for(size_t c=0;c<N;c++)h[c]=U0; cudaMemcpy(u,h,N*4,cudaMemcpyHostToDevice); cudaMemset(v,0,N*4);cudaMemset(w,0,N*4);
   k_force<<<GBn(n0),TB>>>(n0,Fx,Fy,xt,c0,R,thr,lat,eps);
   auto sm=[&](int l,int it){for(int t=0;t<it;t++){smooth<<<GBn(nn[l]),TB>>>(p[l],rhs[l],nn[l],h2[l],0);smooth<<<GBn(nn[l]),TB>>>(p[l],rhs[l],nn[l],h2[l],1);}};
   auto vcyc=[&](){ for(int l=0;l<L-1;l++){sm(l,2);residual<<<GBn(nn[l]),TB>>>(p[l],rhs[l],r[l],nn[l],ih2[l]);
       restr<<<GBn(nn[l+1]),TB>>>(r[l],rhs[l+1],nn[l+1]);zero<<<(((size_t)nn[l+1]*nn[l+1]*nn[l+1])+255)/256,256>>>(p[l+1],(size_t)nn[l+1]*nn[l+1]*nn[l+1]);}
     sm(L-1,30); for(int l=L-2;l>=0;l--){prolong<<<GBn(nn[l+1]),TB>>>(p[l+1],p[l],nn[l+1]);sm(l,2);} };
   int steps=(int)(140.0/dt);
   for(int s=0;s<steps;s++){
     k_predict<<<GBn(n0),TB>>>(n0,u,v,w,Fx,Fy,us,vs,ws,idx,dx,Cs,nu,dt,nutMax);
     k_div<<<GBn(n0),TB>>>(n0,us,vs,ws,rhs[0],idx,dt);
     for(int q=0;q<Pit;q++){vcyc();k_bcp<<<GBn(n0),TB>>>(n0,p[0]);}
     k_corr<<<GBn(n0),TB>>>(n0,us,vs,ws,p[0],u,v,w,idx,dt);
     k_bc<<<GBn(n0),TB>>>(n0,u,U0,0);k_bc<<<GBn(n0),TB>>>(n0,v,U0,1);k_bc<<<GBn(n0),TB>>>(n0,w,U0,2);
   }
   cudaDeviceSynchronize(); cudaMemcpy(h,u,N*4,cudaMemcpyDeviceToHost);
   int kc=n0/2; double offD=0; printf("    [n=%d lat=%.2f] 下游偏移: ",n0,lat);
   for(int dd=2;dd<=6;dd++){ int xw=xt+(int)(dd*Dgrid); if(xw>=n0-3)break; double num=0,den=0;
     for(int j=4;j<n0-4;j++){ float def=U0-h[ID(xw,j,kc,n0)]; if(def>0.08f){num+=(j-c0)*def;den+=def;} }
     double o=(den>0)?num/den/Dgrid:0; printf("%dD=%.3f ",dd,o); offD=o; } printf("\n");
   for(int l=0;l<L;l++){cudaFree(p[l]);cudaFree(rhs[l]);cudaFree(r[l]);} for(float*q:{u,v,w,us,vs,ws,Fx,Fy})cudaFree(q);
   return offD;
}
int main(){
   printf("=== 高保真SOWFA 阶段2正确版: 3分量不可压PISO+多重网格 + curled wake ===\n");
   printf("  PISO压力投影让大横向力稳定(显式步发散), 验证大偏航尾流偏移:\n");
   float* h=new float[(size_t)192*192*192];
   printf("  大域192格(12D), PISO稳定, 测远下游curled wake累积:\n");
   run(192,16,0.0f, 0.08f,0.10f,h); printf("  ↑lat=0基线(看噪声水平)\n");
   double a=run(192,16,0.6f, 0.08f,0.10f,h); printf("  ↑lat=0.6大偏航, 远下游累积偏移=%.3fD\n",a);
   printf("  --- 大偏航8D偏移 %.3fD: %s 真实0.3-0.7D ---\n",a,(a>0.3)?"★达到真实量级":"累积中/需更强涡量(进阶段3真实ALM)");
   return 0;
}
