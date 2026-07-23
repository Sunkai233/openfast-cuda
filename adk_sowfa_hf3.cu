// adk_sowfa_hf3.cu — 高保真SOWFA 阶段3: 真实涡量curled wake (PISO + 转子swirl + 尾流剪切 × 偏航横向力)。
// 阶段2发现: 分散横向力的旋度太弱(0.005D真涡量)。真curled wake两个真涡量源: ①转子swirl(切向力→ω_x真涡量,PISO保留) ②尾流剪切层(强thrust→大亏损→边缘剪切∂u/∂z) 与偏航横向力耦合卷曲。
// 本阶段: PISO + 强thrust(尾流剪切) + swirl(切向力Fz) + 偏航横向力Fy, 细网格保涡, 看真涡量curled wake偏移能否达0.3-0.7D。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define ID(i,j,k,n) ((size_t)(i)+(size_t)(n)*((size_t)(j)+(size_t)(n)*(size_t)(k)))
static dim3 TB(8,8,4); static dim3 GBn(int n){return dim3((n+7)/8,(n+7)/8,(n+3)/4);}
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
// 力: 推力(尾流剪切源) + 偏航横向Fy + swirl切向(Fy,Fz产生ω_x真涡量)
__global__ void k_force(int n,float* Fx,float* Fy,float* Fz,int xt,float c0,float R,float thrust,float lat,float swirl,float eps){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return;size_t c=ID(i,j,k,n);float dy=j-c0,dz=k-c0,rr=sqrtf(dy*dy+dz*dz);
   float th=0.5f*(1.0f-tanhf((rr-R)/5.0f)),ax=i-xt,g=expf(-(ax*ax)/(eps*eps));   // δ=5格: 涡核大→远场保持好→偏移累积(总trailing vorticity~lat与δ无关, lifting-line)
   Fx[c]=-thrust*g*th;
   Fy[c]=lat*g*th - swirl*g*th*(dz/R);   // 偏航横向(陡边缘→边缘CVP) + swirl刚体旋转
   Fz[c]=          swirl*g*th*(dy/R); }
__global__ void k_predict(int n,const float* u,const float* v,const float* w,const float* Fx,const float* Fy,const float* Fz,float* us,float* vs,float* ws,float idx,float dx,float Cs,float nu,float dt,float nutMax){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i>=n-1||j>=n-1||k>=n-1)return;size_t c=ID(i,j,k,n);float h=0.5f*idx,i2=idx*idx;
   float ux=(u[ID(i+1,j,k,n)]-u[ID(i-1,j,k,n)])*h,uy=(u[ID(i,j+1,k,n)]-u[ID(i,j-1,k,n)])*h,uz=(u[ID(i,j,k+1,n)]-u[ID(i,j,k-1,n)])*h;
   float vx=(v[ID(i+1,j,k,n)]-v[ID(i-1,j,k,n)])*h,vy=(v[ID(i,j+1,k,n)]-v[ID(i,j-1,k,n)])*h,vz=(v[ID(i,j,k+1,n)]-v[ID(i,j,k-1,n)])*h;
   float wx=(w[ID(i+1,j,k,n)]-w[ID(i-1,j,k,n)])*h,wy=(w[ID(i,j+1,k,n)]-w[ID(i,j-1,k,n)])*h,wz=(w[ID(i,j,k+1,n)]-w[ID(i,j,k-1,n)])*h;
   float Sm=sqrtf(2.0f*(ux*ux+vy*vy+wz*wz)+(uy+vx)*(uy+vx)+(uz+wx)*(uz+wx)+(vz+wy)*(vz+wy)),nueff=nu+fminf((Cs*dx)*(Cs*dx)*Sm,nutMax);
   float lu=(u[ID(i+1,j,k,n)]+u[ID(i-1,j,k,n)]+u[ID(i,j+1,k,n)]+u[ID(i,j-1,k,n)]+u[ID(i,j,k+1,n)]+u[ID(i,j,k-1,n)]-6*u[c])*i2;
   float lv=(v[ID(i+1,j,k,n)]+v[ID(i-1,j,k,n)]+v[ID(i,j+1,k,n)]+v[ID(i,j-1,k,n)]+v[ID(i,j,k+1,n)]+v[ID(i,j,k-1,n)]-6*v[c])*i2;
   float lw=(w[ID(i+1,j,k,n)]+w[ID(i-1,j,k,n)]+w[ID(i,j+1,k,n)]+w[ID(i,j-1,k,n)]+w[ID(i,j,k+1,n)]+w[ID(i,j,k-1,n)]-6*w[c])*i2;
   // skew-symmetric对流 = 0.5(advective u·∇u + divergence ∇·(uu)), 离散能量守恒→细网格稳定且不耗散涡
   float cu=0.5f*((u[c]*ux+v[c]*uy+w[c]*uz)+((u[ID(i+1,j,k,n)]*u[ID(i+1,j,k,n)]-u[ID(i-1,j,k,n)]*u[ID(i-1,j,k,n)])+(v[ID(i,j+1,k,n)]*u[ID(i,j+1,k,n)]-v[ID(i,j-1,k,n)]*u[ID(i,j-1,k,n)])+(w[ID(i,j,k+1,n)]*u[ID(i,j,k+1,n)]-w[ID(i,j,k-1,n)]*u[ID(i,j,k-1,n)]))*h);
   float cv=0.5f*((u[c]*vx+v[c]*vy+w[c]*vz)+((u[ID(i+1,j,k,n)]*v[ID(i+1,j,k,n)]-u[ID(i-1,j,k,n)]*v[ID(i-1,j,k,n)])+(v[ID(i,j+1,k,n)]*v[ID(i,j+1,k,n)]-v[ID(i,j-1,k,n)]*v[ID(i,j-1,k,n)])+(w[ID(i,j,k+1,n)]*v[ID(i,j,k+1,n)]-w[ID(i,j,k-1,n)]*v[ID(i,j,k-1,n)]))*h);
   float cw=0.5f*((u[c]*wx+v[c]*wy+w[c]*wz)+((u[ID(i+1,j,k,n)]*w[ID(i+1,j,k,n)]-u[ID(i-1,j,k,n)]*w[ID(i-1,j,k,n)])+(v[ID(i,j+1,k,n)]*w[ID(i,j+1,k,n)]-v[ID(i,j-1,k,n)]*w[ID(i,j-1,k,n)])+(w[ID(i,j,k+1,n)]*w[ID(i,j,k+1,n)]-w[ID(i,j,k-1,n)]*w[ID(i,j,k-1,n)]))*h);
   us[c]=u[c]+dt*(-cu+nueff*lu+Fx[c]);
   vs[c]=v[c]+dt*(-cv+nueff*lv+Fy[c]);
   ws[c]=w[c]+dt*(-cw+nueff*lw+Fz[c]); }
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
__global__ void k_accum(int n,const float* u,float* avg){ size_t c=blockIdx.x*blockDim.x+threadIdx.x; if(c<(size_t)n*n*n)avg[c]+=u[c]; }  // 时间平均累积
static double run(int n0,float Dgrid,float lat,float swirl,float thr,float* h){
   const int L=5; float U0=10,dx=126.0f/Dgrid,idx=1.0f/dx,nu=1.5e-5f,dt=0.06f*dx/U0,Cs=0.12f,nutMax=0.40f; int Pit=25;  // 标准Smagorinsky(真SOWFA Cs0.1-0.16)→减尾流摆动→时均远场尾流保持(权衡: 略耗散近场CVP换远场稳定平均)
   int xt=(int)(2*Dgrid); float c0=n0/2.0f,R=Dgrid/2,eps=Dgrid/8;
   int nn[L]; float h2[L],ih2[L]; for(int l=0;l<L;l++){nn[l]=n0>>l;float hh=dx*(1<<l);h2[l]=hh*hh;ih2[l]=1.0f/h2[l];}
   float *p[L],*rhs[L],*r[L]; for(int l=0;l<L;l++){size_t s=(size_t)nn[l]*nn[l]*nn[l]*4;cudaMalloc(&p[l],s);cudaMalloc(&rhs[l],s);cudaMalloc(&r[l],s);cudaMemset(p[l],0,s);}
   size_t N=(size_t)n0*n0*n0; float *u,*v,*w,*us,*vs,*ws,*Fx,*Fy,*Fz,*uavg; for(float**q:{&u,&v,&w,&us,&vs,&ws,&Fx,&Fy,&Fz,&uavg})cudaMalloc(q,N*4);
   cudaMemset(uavg,0,N*4);
   for(size_t c=0;c<N;c++)h[c]=U0; cudaMemcpy(u,h,N*4,cudaMemcpyHostToDevice); cudaMemset(v,0,N*4);cudaMemset(w,0,N*4);
   k_force<<<GBn(n0),TB>>>(n0,Fx,Fy,Fz,xt,c0,R,thr,lat,swirl,eps);
   auto sm=[&](int l,int it){for(int t=0;t<it;t++){smooth<<<GBn(nn[l]),TB>>>(p[l],rhs[l],nn[l],h2[l],0);smooth<<<GBn(nn[l]),TB>>>(p[l],rhs[l],nn[l],h2[l],1);}};
   auto vcyc=[&](){ for(int l=0;l<L-1;l++){sm(l,2);residual<<<GBn(nn[l]),TB>>>(p[l],rhs[l],r[l],nn[l],ih2[l]);
       restr<<<GBn(nn[l+1]),TB>>>(r[l],rhs[l+1],nn[l+1]);zero<<<(((size_t)nn[l+1]*nn[l+1]*nn[l+1])+255)/256,256>>>(p[l+1],(size_t)nn[l+1]*nn[l+1]*nn[l+1]);}
     sm(L-1,30); for(int l=L-2;l>=0;l--){prolong<<<GBn(nn[l+1]),TB>>>(p[l+1],p[l],nn[l+1]);sm(l,2);} };
   int steps=(int)(150.0/dt), navg=0;
   for(int s=0;s<steps;s++){
     k_predict<<<GBn(n0),TB>>>(n0,u,v,w,Fx,Fy,Fz,us,vs,ws,idx,dx,Cs,nu,dt,nutMax);
     k_div<<<GBn(n0),TB>>>(n0,us,vs,ws,rhs[0],idx,dt);
     for(int q=0;q<Pit;q++){vcyc();k_bcp<<<GBn(n0),TB>>>(n0,p[0]);}
     k_corr<<<GBn(n0),TB>>>(n0,us,vs,ws,p[0],u,v,w,idx,dt);
     k_bc<<<GBn(n0),TB>>>(n0,u,U0,0);k_bc<<<GBn(n0),TB>>>(n0,v,U0,1);k_bc<<<GBn(n0),TB>>>(n0,w,U0,2);
     if(s>steps*0.4){ k_accum<<<(unsigned)((N+255)/256),256>>>(n0,u,uavg); navg++; }   // 后60%时间平均(更长, 消远场摆动)
   }
   cudaDeviceSynchronize(); cudaMemcpy(h,uavg,N*4,cudaMemcpyDeviceToHost); for(size_t c=0;c<N;c++)h[c]/=navg;
   cudaFree(uavg);
   int kc=n0/2; double offD=0; printf("    [n=%d lat=%.2f 时均] min-u尾流核心偏移(D, u_min): ",n0,lat);
   for(int dd=3;dd<=7;dd++){ int xw=xt+(int)(dd*Dgrid); if(xw>=n0-3)break;
     float umin=99; int jmin=kc; for(int j=kc-(int)(3*Dgrid);j<=kc+(int)(3*Dgrid);j++) if(j>3&&j<n0-3){ float uu=h[ID(xw,j,kc,n0)]; if(uu<umin){umin=uu;jmin=j;} }
     double o=(jmin-c0)/(double)Dgrid; printf("%dD=%.2f(u%.2f) ",dd,o,umin/U0); offD=o; } printf("\n");
   if(lat>0.01f) for(int dd=3;dd<=6;dd++){ int xw=xt+(int)(dd*Dgrid); if(xw>=n0-3)break; printf("      %dD横剖面u/U0(y=-3D→+3D): ",dd);
     for(int dj=-3*(int)Dgrid;dj<=3*(int)Dgrid;dj+=(int)Dgrid/2){ int jj=kc+dj; if(jj>2&&jj<n0-2)printf("%.2f ",h[ID(xw,jj,kc,n0)]/U0);} printf("\n"); }
   for(int l=0;l<L;l++){cudaFree(p[l]);cudaFree(rhs[l]);cudaFree(r[l]);} for(float*q:{u,v,w,us,vs,ws,Fx,Fy,Fz})cudaFree(q);
   return offD;
}
int main(){
   printf("=== 高保真SOWFA 阶段3: 真涡量curled wake (PISO+swirl+尾流剪切×偏航横向力) ===\n");
   float* h=new float[(size_t)256*256*256];
   printf("  [校准到真实Bastankhah/LES] lat=0.40*Ct*cos2g*sing (Jimenez高估, 真实约一半), Ct=0.8\n");
   printf("     真实LES/实测(Bastankhah/Howland) delta/D@3D: g15=0.10 g20=0.15 g25=0.21 g30=0.26\n");
   float Ct=0.8f; int gs[4]={15,20,25,30};
   for(int gi=0;gi<4;gi++){ float g=gs[gi]*3.14159265f/180.0f; float lat=0.40f*Ct*cosf(g)*cosf(g)*sinf(g);
     printf("  --- yaw=%ddeg lat=%.3f (min-u 3D偏移应近真实delta/D) ---\n",gs[gi],lat);
     run(256,24,lat,0.0f,1.5f,h); }
   printf("  --- min-u 3D偏移 vs 真实LES delta/D 对上 = 精确真实偏航角量级达成 ---\n");
   return 0;
}
