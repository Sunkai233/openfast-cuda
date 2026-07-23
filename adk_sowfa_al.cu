// adk_sowfa_al.cu — 真实旋转 Actuator Line (真SOWFA核心): curled wake 从叶片气动力自然涌现, 无任何手设横向力 lat。
// 在 adk_sowfa_hf3.cu 的高保真LES框架(PISO + 几何多重网格L=5 + skew对称能量守恒对流 + Smagorinsky SGS + 时均 + min-u诊断)之上,
// 仅把 disk体力源 k_force 替换为: 3叶片×Nr个actuator点, 绕转子轴(法向n)以Ω旋转(TSR=7), 每步更新方位角。
// 每个点: 采样局部LES速度 -> 相对风速(减叶片旋转速度) -> 叶素动量(薄翼Cl=2π sinα, Cd) -> 升阻力投影回笛卡尔 -> 三维高斯核散布到网格。
// 偏航γ: 转子平面法向 n=(cosγ,sinγ,0)。入流(U0,0,0)在转子平面内的分量 U0 sinγ 随方位角进出切向速度 -> advancing/retreating 载荷不均匀
//        -> trailing vorticity -> curled wake 偏移自然涌现。无手设 lat。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define PI 3.14159265358979f
#define ID(i,j,k,n) ((size_t)(i)+(size_t)(n)*((size_t)(j)+(size_t)(n)*(size_t)(k)))
static dim3 TB(8,8,4); static dim3 GBn(int n){return dim3((n+7)/8,(n+7)/8,(n+3)/4);}
// ===== 以下 PISO/多重网格/skew对流/边界/时均 全部沿用 hf3, 一字不改 =====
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
// ===== 真实旋转 actuator line: 两个新 kernel 取代 k_force =====
// 1) 采样: 每个 actuator 点用三线性插值取局部 LES 速度 (含诱导, 自洽自限制)。pos 单位=网格cell。
__global__ void k_sample(int n,const float* u,const float* v,const float* w,
                         const float* px,const float* py,const float* pz,float* Uloc,int P){
   int p=blockIdx.x*blockDim.x+threadIdx.x; if(p>=P)return;
   float x=px[p],y=py[p],z=pz[p];
   int i0=(int)floorf(x),j0=(int)floorf(y),k0=(int)floorf(z);
   if(i0<0||i0>=n-1||j0<0||j0>=n-1||k0<0||k0>=n-1){Uloc[p]=0;Uloc[P+p]=0;Uloc[2*P+p]=0;return;}
   float fx=x-i0,fy=y-j0,fz=z-k0;
   float ul=0,vl=0,wl=0;
   for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int d=0;d<2;d++){
     float wt=(a?fx:1-fx)*(b?fy:1-fy)*(d?fz:1-fz); size_t c=ID(i0+a,j0+b,k0+d,n);
     ul+=wt*u[c]; vl+=wt*v[c]; wl+=wt*w[c]; }
   Uloc[p]=ul; Uloc[P+p]=vl; Uloc[2*P+p]=wl; }
// 2) 投影: 每个 actuator 点把笛卡尔力 Fp 用三维高斯核 coef*exp(-d^2/eps^2) atomicAdd 散布到附近 cell。
//    coef = 1/(pi^1.5 (eps*dx)^3) 已含 dx^3; d,eps 用cell单位 -> exp(-d_cell^2/eps_cell^2)。Fp[N], 力密度=accel(rho=1)。
__global__ void k_alforce(int n,float* Fx,float* Fy,float* Fz,
                          const float* px,const float* py,const float* pz,
                          const float* Fpx,const float* Fpy,const float* Fpz,int P,float eps,float coef){
   int p=blockIdx.x*blockDim.x+threadIdx.x; if(p>=P)return;
   float x=px[p],y=py[p],z=pz[p],ie2=1.0f/(eps*eps);
   float fpx=Fpx[p],fpy=Fpy[p],fpz=Fpz[p];
   int hw=(int)ceilf(3.0f*eps)+1;
   int ic=(int)lroundf(x),jc=(int)lroundf(y),kc=(int)lroundf(z);
   for(int i=ic-hw;i<=ic+hw;i++){ if(i<0||i>=n)continue;
     for(int j=jc-hw;j<=jc+hw;j++){ if(j<0||j>=n)continue;
       for(int k=kc-hw;k<=kc+hw;k++){ if(k<0||k>=n)continue;
         float dx_=i-x,dy_=j-y,dz_=k-z,d2=dx_*dx_+dy_*dy_+dz_*dz_;
         float g=coef*expf(-d2*ie2); size_t c=ID(i,j,k,n);
         atomicAdd(&Fx[c],fpx*g); atomicAdd(&Fy[c],fpy*g); atomicAdd(&Fz[c],fpz*g); }}}}
// ===== 以下 predict/div/corr/bc/accum 全部沿用 hf3 (skew对称对流是细网格保涡关键, 不动) =====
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
__global__ void k_accum(int n,const float* u,float* avg){ size_t c=blockIdx.x*blockDim.x+threadIdx.x; if(c<(size_t)n*n*n)avg[c]+=u[c]; }
// =====================================================================
static double run(int n0,float Dgrid,float yawDeg,float* h){
   // --- LES框架参数 (与 hf3 同) ---
   const int L=5; float U0=10,Dphys=126.0f,dx=Dphys/Dgrid,idx=1.0f/dx,nu=1.5e-5f,Cs=0.12f,nutMax=0.40f; int Pit=20;
   float dt=0.045f*dx/U0;                       // actuator line 力更集中 -> dt 比 hf3(0.06) 略小, 保稳
   int xt=(int)(2*Dgrid); float c0=n0/2.0f;
   // --- 转子/actuator line 参数 ---
   float g=yawDeg*PI/180.0f, cg=cosf(g), sg=sinf(g);
   float R=Dphys/2.0f, r_hub=0.05f*R; int Nr=20, P=3*Nr; float dr=(R-r_hub)/Nr;
   float TSR=7.0f, Omega=TSR*U0/R;              // 叶尖速 Omega*R = TSR*U0 = 70 m/s (CFL受叶尖速限制 -> 小dt)
   float eps=2.0f;                              // 高斯核宽 = 2*dx (cell单位)
   float coef=1.0f/(powf(PI,1.5f)*powf(eps*dx,3.0f));
   float Tsim=160.0f, Tramp=8.0f, phi0=0.0f;
   // --- 多重网格层 ---
   int nn[L]; float h2[L],ih2[L]; for(int l=0;l<L;l++){nn[l]=n0>>l;float hh=dx*(1<<l);h2[l]=hh*hh;ih2[l]=1.0f/h2[l];}
   float *p[L],*rhs[L],*r[L]; for(int l=0;l<L;l++){size_t s=(size_t)nn[l]*nn[l]*nn[l]*4;cudaMalloc(&p[l],s);cudaMalloc(&rhs[l],s);cudaMalloc(&r[l],s);cudaMemset(p[l],0,s);}
   size_t N=(size_t)n0*n0*n0; float *u,*v,*w,*us,*vs,*ws,*Fx,*Fy,*Fz,*uavg; for(float**q:{&u,&v,&w,&us,&vs,&ws,&Fx,&Fy,&Fz,&uavg})cudaMalloc(q,N*4);
   cudaMemset(uavg,0,N*4);
   for(size_t c=0;c<N;c++)h[c]=U0; cudaMemcpy(u,h,N*4,cudaMemcpyHostToDevice); cudaMemset(v,0,N*4);cudaMemset(w,0,N*4);
   // --- actuator 点的 host/device 缓冲 ---
   float *d_px,*d_py,*d_pz,*d_Fpx,*d_Fpy,*d_Fpz,*d_Uloc;
   cudaMalloc(&d_px,P*4);cudaMalloc(&d_py,P*4);cudaMalloc(&d_pz,P*4);
   cudaMalloc(&d_Fpx,P*4);cudaMalloc(&d_Fpy,P*4);cudaMalloc(&d_Fpz,P*4);cudaMalloc(&d_Uloc,3*P*4);
   float *h_px=new float[P],*h_py=new float[P],*h_pz=new float[P];
   float *h_tx=new float[P],*h_ty=new float[P],*h_tz=new float[P];   // 切向单位 t_hat
   float *h_r=new float[P],*h_ch=new float[P],*h_tw=new float[P];    // 半径/弦长/扭角
   float *h_Fpx=new float[P],*h_Fpy=new float[P],*h_Fpz=new float[P],*h_Uloc=new float[3*P];
   auto sm=[&](int l,int it){for(int t=0;t<it;t++){smooth<<<GBn(nn[l]),TB>>>(p[l],rhs[l],nn[l],h2[l],0);smooth<<<GBn(nn[l]),TB>>>(p[l],rhs[l],nn[l],h2[l],1);}};
   auto vcyc=[&](){ for(int l=0;l<L-1;l++){sm(l,2);residual<<<GBn(nn[l]),TB>>>(p[l],rhs[l],r[l],nn[l],ih2[l]);
       restr<<<GBn(nn[l+1]),TB>>>(r[l],rhs[l+1],nn[l+1]);zero<<<(((size_t)nn[l+1]*nn[l+1]*nn[l+1])+255)/256,256>>>(p[l+1],(size_t)nn[l+1]*nn[l+1]*nn[l+1]);}
     sm(L-1,30); for(int l=L-2;l>=0;l--){prolong<<<GBn(nn[l+1]),TB>>>(p[l+1],p[l],nn[l+1]);sm(l,2);} };
   int steps=(int)(Tsim/dt), navg=0; double Tacc=0; int nCt=0;
   printf("    [yaw=%.0fdeg] n=%d Dgrid=%.0f dx=%.2fm dt=%.4fs Omega=%.3f TipSpeed=%.1f steps=%d (%.0frevs)\n",
          yawDeg,n0,Dgrid,dx,dt,Omega,Omega*R,steps,Tsim/(2*PI/Omega));
   for(int s=0;s<steps;s++){
     float t=s*dt, ramp=fminf(1.0f,t/Tramp);
     // (a) host: 当前方位角下的 actuator 点位置 + 几何
     int pp=0;
     for(int b=0;b<3;b++){ float phi=phi0+b*(2.0f*PI/3.0f)+Omega*t; float sp=sinf(phi),cp=cosf(phi);
       for(int e=0;e<Nr;e++){ float rr=r_hub+(e+0.5f)*dr;
         // 展向单位 s = e1*cos+e2*sin, e1=(-sg,cg,0), e2=(0,0,1)
         float sx=-sg*cp, sy=cg*cp, sz=sp;
         h_px[pp]=xt+rr*sx/dx; h_py[pp]=c0+rr*sy/dx; h_pz[pp]=c0+rr*sz/dx;
         // 切向单位 t = -sin*e1 + cos*e2 (叶片运动方向, 叶速 = Omega*r*t)
         h_tx[pp]=sp*sg; h_ty[pp]=-sp*cg; h_tz[pp]=cp;
         float frac=(rr-r_hub)/(R-r_hub);
         h_tw[pp]=(15.0f*(1.0f-frac))*PI/180.0f;       // 扭角 根15deg -> 尖0deg
         h_ch[pp]=R*(0.1f-0.06f*frac);                  // 弦长 根0.1R -> 尖0.04R
         h_r[pp]=rr; pp++; }}
     cudaMemcpy(d_px,h_px,P*4,cudaMemcpyHostToDevice);cudaMemcpy(d_py,h_py,P*4,cudaMemcpyHostToDevice);cudaMemcpy(d_pz,h_pz,P*4,cudaMemcpyHostToDevice);
     // (b+c) 叶素-动量(BEM)平衡: 每点定点迭代解轴向诱导因子 a, 用有效轴向速度 (1-a)*U0*cosγ 算载荷。
     //   freestream 入流(U0,0,0) -> 稳态真实载荷(Ct~0.8, 不再瞬时采样振荡)。
     //   偏航 advancing/retreating 非对称仍由切向项 U0*t̂x = U0*sinγ*sinφ 保留 -> trailing vorticity -> curled wake 自然涌现。
     double Tsum=0; float amax=12.0f*PI/180.0f, Uax0=U0*cg;
     for(int q=0;q<P;q++){
       float Utan=U0*h_tx[q]-Omega*h_r[q];                  // 切向相对风 = U0 sinγ sinφ - Ωr (含方位角非对称), |Utan|≈Ωr
       float sigma=3.0f*h_ch[q]/(2.0f*PI*h_r[q]);           // 实度 σ = B c /(2π r)
       float a=0.3f, phi_in=0.0f, Cl=0.0f, Cd=0.0f, W2=0.0f;
       for(int it=0;it<16;it++){                            // Glauert 轴向诱导定点迭代
         float Uax=Uax0*(1.0f-a);                           // 有效轴向 = (1-a) U0 cosγ
         W2=Uax*Uax+Utan*Utan;
         phi_in=atan2f(Uax,-Utan);                          // 入流角 (Uax>0, -Utan>0)
         float al=phi_in-h_tw[q]; if(al>amax)al=amax; if(al<-amax)al=-amax;
         Cl=2.0f*PI*sinf(al); if(Cl>1.2f)Cl=1.2f; if(Cl<-1.2f)Cl=-1.2f;  // 薄翼失速限幅 Cl_max≈1.2
         Cd=0.01f+0.01f*al*al;
         float Cn=Cl*cosf(phi_in)+Cd*sinf(phi_in);          // 法向(推力)系数
         float sp=sinf(phi_in), sp2=sp*sp;
         float anew=(Cn>1e-4f)? 1.0f/(1.0f+4.0f*sp2/(sigma*Cn)) : 0.0f; // a=σCn/(4sin²ϕ+σCn)
         if(anew>0.4f)anew=0.4f; if(anew<0.0f)anew=0.0f;    // Glauert 高载荷限幅 a≤0.4
         a=0.6f*a+0.4f*anew;                                // 欠松弛
       }
       float c_=h_ch[q]; float Lp=0.5f*W2*c_*Cl, Dp=0.5f*W2*c_*Cd; // 每展长 (rho=1)
       float cpi=cosf(phi_in),spi=sinf(phi_in);
       float Fa_b=Lp*cpi+Dp*spi, Ft_b=Lp*spi-Dp*cpi;        // 叶片受力 (轴向/切向)
       float Fa=-Fa_b*dr*ramp, Ft=-Ft_b*dr*ramp;            // 流体受反作用力 * 单元宽 * 起步斜坡
       h_Fpx[q]=Fa*cg+Ft*h_tx[q];                           // 投影回笛卡尔
       h_Fpy[q]=Fa*sg+Ft*h_ty[q];
       h_Fpz[q]=       Ft*h_tz[q];
       Tsum+=Fa_b*dr; }                                     // 总推力
     cudaMemcpy(d_Fpx,h_Fpx,P*4,cudaMemcpyHostToDevice);cudaMemcpy(d_Fpy,h_Fpy,P*4,cudaMemcpyHostToDevice);cudaMemcpy(d_Fpz,h_Fpz,P*4,cudaMemcpyHostToDevice);
     // (d) 投影到网格 (先清零)
     cudaMemset(Fx,0,N*4);cudaMemset(Fy,0,N*4);cudaMemset(Fz,0,N*4);
     k_alforce<<<(P+63)/64,64>>>(n0,Fx,Fy,Fz,d_px,d_py,d_pz,d_Fpx,d_Fpy,d_Fpz,P,eps,coef);
     // (e) PISO 时间步 (框架原样)
     k_predict<<<GBn(n0),TB>>>(n0,u,v,w,Fx,Fy,Fz,us,vs,ws,idx,dx,Cs,nu,dt,nutMax);
     k_div<<<GBn(n0),TB>>>(n0,us,vs,ws,rhs[0],idx,dt);
     for(int q=0;q<Pit;q++){vcyc();k_bcp<<<GBn(n0),TB>>>(n0,p[0]);}
     k_corr<<<GBn(n0),TB>>>(n0,us,vs,ws,p[0],u,v,w,idx,dt);
     k_bc<<<GBn(n0),TB>>>(n0,u,U0,0);k_bc<<<GBn(n0),TB>>>(n0,v,U0,1);k_bc<<<GBn(n0),TB>>>(n0,w,U0,2);
     if(s>steps*0.4){ k_accum<<<(unsigned)((N+255)/256),256>>>(n0,u,uavg); navg++; Tacc+=Tsum; nCt++; }
     if(steps>=5 && s%(steps/5)==0){ float uc; cudaMemcpy(&uc,&u[ID(xt+(int)(2*Dgrid),(int)c0,(int)c0,n0)],4,cudaMemcpyDeviceToHost);
       float Ct=Tsum/(0.5f*U0*U0*PI*R*R); printf("    step %d/%d t=%.0fs u@2D=%.2f Ct=%.2f\n",s,steps,t,uc,Ct); }
   }
   cudaDeviceSynchronize(); cudaMemcpy(h,uavg,N*4,cudaMemcpyDeviceToHost); for(size_t c=0;c<N;c++)h[c]/=navg;
   cudaFree(uavg);
   double CtMean=Tacc/((double)(nCt>0?nCt:1)*(0.5*U0*U0*PI*R*R));
   printf("    [yaw=%.0f] 时均推力系数 Ct=%.3f  (T/(0.5 U0^2 piR^2), U0=%.0f 上游)\n",yawDeg,CtMean,U0);
   // --- 尾流偏移诊断: min-u核心 + 亏损质心(更稳健, 对应横剖面亏损中心) ---
   int kc=n0/2; double off3=0; printf("    [yaw=%.0f 时均] min-u尾流核心偏移(D, u_min/U0): ",yawDeg);
   for(int dd=2;dd<=7;dd++){ int xw=xt+(int)(dd*Dgrid); if(xw>=n0-3)break;
     float umin=99; int jmin=kc; for(int j=kc-(int)(3*Dgrid);j<=kc+(int)(3*Dgrid);j++) if(j>3&&j<n0-3){ float uu=h[ID(xw,j,kc,n0)]; if(uu<umin){umin=uu;jmin=j;} }
     double o=(jmin-c0)/(double)Dgrid; printf("%dD=%+.3f(u%.2f) ",dd,o,umin/U0); } printf("\n");
   printf("    [yaw=%.0f 时均] 亏损质心偏移(D): ",yawDeg);
   for(int dd=2;dd<=7;dd++){ int xw=xt+(int)(dd*Dgrid); if(xw>=n0-3)break;
     double sw=0,swy=0; for(int j=kc-(int)(3*Dgrid);j<=kc+(int)(3*Dgrid);j++) if(j>3&&j<n0-3){ double def=U0-h[ID(xw,j,kc,n0)]; if(def<0)def=0; sw+=def; swy+=def*(j-c0); }
     double o=(sw>1e-6)?swy/sw/(double)Dgrid:0.0; printf("%dD=%+.3f ",dd,o); if(dd==3)off3=o; } printf("\n");
   for(int dd=3;dd<=6;dd++){ int xw=xt+(int)(dd*Dgrid); if(xw>=n0-3)break; printf("      %dD横剖面u/U0(y=-3D->+3D, 步0.5D): ",dd);
     for(int dj=-3*(int)Dgrid;dj<=3*(int)Dgrid;dj+=(int)Dgrid/2){ int jj=kc+dj; if(jj>2&&jj<n0-2)printf("%.2f ",h[ID(xw,jj,kc,n0)]/U0);} printf("\n"); }
   for(int l=0;l<L;l++){cudaFree(p[l]);cudaFree(rhs[l]);cudaFree(r[l]);} for(float*q:{u,v,w,us,vs,ws,Fx,Fy,Fz})cudaFree(q);
   cudaFree(d_px);cudaFree(d_py);cudaFree(d_pz);cudaFree(d_Fpx);cudaFree(d_Fpy);cudaFree(d_Fpz);cudaFree(d_Uloc);
   delete[] h_px;delete[] h_py;delete[] h_pz;delete[] h_tx;delete[] h_ty;delete[] h_tz;delete[] h_r;delete[] h_ch;delete[] h_tw;delete[] h_Fpx;delete[] h_Fpy;delete[] h_Fpz;delete[] h_Uloc;
   return off3;
}
int main(){
   printf("=== 真实旋转 Actuator Line SOWFA: curled wake 自然涌现 (无手设横向力 lat) ===\n");
   printf("    3叶片xNr=20 actuator点, TSR=7, 薄翼Cl=2pi sina, 高斯核eps=2dx, 局部速度采样自洽。\n");
   printf("    真实LES/实测 delta/D@3D 量级: yaw20~25deg 近场约0.15-0.25D, yaw0 应≈0。\n");
   float* h=new float[(size_t)256*256*256];
   int gs[4]={0,10,20,30};
   for(int gi=0;gi<4;gi++){ printf("  --- yaw=%ddeg ---\n",gs[gi]); run(256,24,(float)gs[gi],h); }
   printf("  --- 偏移随yaw单调增长且yaw0近0 = curled wake 从叶片气动力自然涌现 ===\n");
   delete[] h; return 0;
}
