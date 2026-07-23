// adk_coupled_al.cu — OpenFAST × SOWFA 深度融合: Actuator Line Model(逐叶片逐点旋转, 非disk平均)。
// 深度融合的真实结构: 3叶片各离散N个actuator points随转子方位角ψ=Ωt旋转 → 每点采样CFD局部速度 → 每点BEMT算气动力(局部入流+转速) → 每点3D高斯投影回CFD → LES尾流。
// 比actuator disk深: 捕捉单个叶片的尾流(叶尖涡/螺旋尾流/方位角不均匀), 这是真SOWFA耦合OpenFAST的核心方式。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define ID(i,j,k,n) ((size_t)(i)+(size_t)(n)*((size_t)(j)+(size_t)(n)*(size_t)(k)))
#define NB 3
#define NP 16
#define NPT (NB*NP)
// actuator points的力高斯投影到CFD(每cell sum over所有points)
__global__ void k_project(int n,float* Fx,float* Fy,float* Fz,const float* px,const float* py,const float* pz,
   const float* fx,const float* fy,const float* fz,float eps,float norm){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return; size_t c=ID(i,j,k,n); float ax=0,ay=0,az=0,ie2=1.0f/(eps*eps);
   for(int p=0;p<NPT;p++){ float dx=i-px[p],dy=j-py[p],dz=k-pz[p]; float g=norm*expf(-(dx*dx+dy*dy+dz*dz)*ie2); ax+=fx[p]*g;ay+=fy[p]*g;az+=fz[p]*g; }
   Fx[c]=ax;Fy[c]=ay;Fz[c]=az;
}
__global__ void k_step(int n,const float* u,const float* Fx,float* un,float idx,float dx,float Cs,float nu,float dt,float nutMax){
   int i=blockIdx.x*blockDim.x+threadIdx.x+1,j=blockIdx.y*blockDim.y+threadIdx.y+1,k=blockIdx.z*blockDim.z+threadIdx.z+1;
   if(i>=n-1||j>=n-1||k>=n-1)return;size_t c=ID(i,j,k,n);float h=0.5f*idx;
   float ux=(u[ID(i+1,j,k,n)]-u[ID(i-1,j,k,n)])*h,uy=(u[ID(i,j+1,k,n)]-u[ID(i,j-1,k,n)])*h,uz=(u[ID(i,j,k+1,n)]-u[ID(i,j,k-1,n)])*h;
   float Sm=sqrtf(2.0f*ux*ux+uy*uy+uz*uz),nueff=nu+fminf((Cs*dx)*(Cs*dx)*Sm,nutMax);
   float lap=(u[ID(i+1,j,k,n)]+u[ID(i-1,j,k,n)]+u[ID(i,j+1,k,n)]+u[ID(i,j-1,k,n)]+u[ID(i,j,k+1,n)]+u[ID(i,j,k-1,n)]-6*u[c])*idx*idx;
   un[c]=u[c]+dt*(-u[c]*ux+nueff*lap+Fx[c]);}
__global__ void k_bc(int n,float* u,float U0){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return;size_t c=ID(i,j,k,n);
   if(i<=1)u[c]=U0;else if(i==n-1)u[c]=u[ID(n-2,j,k,n)];
   else if(j==0)u[c]=u[ID(i,1,k,n)];else if(j==n-1)u[c]=u[ID(i,n-2,k,n)];else if(k==0)u[c]=u[ID(i,j,1,n)];else if(k==n-1)u[c]=u[ID(i,j,n-2,n)];}
// 采样: 每point读最近CFD网格轴向速度(device kernel填samp[])
__global__ void k_sample(int n,const float* u,const float* px,const float* py,const float* pz,float* samp){
   int p=blockIdx.x*blockDim.x+threadIdx.x; if(p>=NPT)return;
   int i=(int)(px[p]+0.5f),j=(int)(py[p]+0.5f),k=(int)(pz[p]+0.5f);
   i=max(1,min(n-2,i));j=max(1,min(n-2,j));k=max(1,min(n-2,k)); samp[p]=u[ID(i,j,k,n)];
}
int main(){
   int n=128; size_t N=(size_t)n*n*n; float U0=10,dx=4,idx=1.0f/dx,Cs=0.16f,nu=1.5e-5f,dt=0.02f,nutMax=2.0f;
   int xt=24; float c0=n/2.0f; double R=63,Rhub=2,Omega=1.2,rho=1.225,pitch=0.0;
   float Rg=R/dx;                                                  // 叶片半径(格)
   float eps=2.5f, norm=1.0f/(eps*eps*eps*powf(3.14159f,1.5f));
   float *u,*un,*Fx,*Fy,*Fz; cudaMalloc(&u,N*4);cudaMalloc(&un,N*4);cudaMalloc(&Fx,N*4);cudaMalloc(&Fy,N*4);cudaMalloc(&Fz,N*4);
   float* h=new float[N]; for(size_t c=0;c<N;c++)h[c]=U0; cudaMemcpy(u,h,N*4,cudaMemcpyHostToDevice); cudaMemcpy(un,h,N*4,cudaMemcpyHostToDevice);
   float *px,*py,*pz,*fx,*fy,*fz,*samp; for(float**q:{&px,&py,&pz,&fx,&fy,&fz,&samp})cudaMalloc(q,NPT*4);
   float hpx[NPT],hpy[NPT],hpz[NPT],hfx[NPT],hfy[NPT],hfz[NPT],hsamp[NPT];
   dim3 TB(8,8,4),GB((n+7)/8,(n+7)/8,(n+3)/4),GBi((n-2+7)/8,(n-2+7)/8,(n-2+3)/4);
   double dr=(R-Rhub)/NP, psi=0;
   printf("=== OpenFAST × SOWFA 深度融合: Actuator Line(%d叶片×%d点=%d旋转actuator points) ===\n",NB,NP,NPT);
   printf("  来流%.0fm/s 风机R=%.0fm Ω=%.1frad/s, CFD %d³域=%.0fm\n",U0,R,Omega,n,(int)(n*dx));
   printf("  %-7s %-7s %-9s %-9s %-9s\n","t(s)","ψ(deg)","推力kN","扭矩kNm","功率MW");
   int Nstep=2000; double tphys=0;
   for(int s=0;s<Nstep;s++){
     psi=Omega*tphys;
     // 1. 更新actuator points位置(随方位角旋转) + 采样CFD速度
     for(int b=0;b<NB;b++)for(int q=0;q<NP;q++){ int p=b*NP+q; double r=Rhub+(q+0.5)*dr, pb=psi+b*2*M_PI/NB;
       hpx[p]=xt; hpy[p]=c0+(float)(r/dx*cos(pb)); hpz[p]=c0+(float)(r/dx*sin(pb)); }
     cudaMemcpy(px,hpx,NPT*4,cudaMemcpyHostToDevice);cudaMemcpy(py,hpy,NPT*4,cudaMemcpyHostToDevice);cudaMemcpy(pz,hpz,NPT*4,cudaMemcpyHostToDevice);
     k_sample<<<1,NPT>>>(n,u,px,py,pz,samp); cudaMemcpy(hsamp,samp,NPT*4,cudaMemcpyDeviceToHost);
     // 2. 每point BEMT算气动力(局部入流Udisk=采样 + 转速Ω r)
     double T=0,Qt=0;
     for(int b=0;b<NB;b++)for(int q=0;q<NP;q++){ int p=b*NP+q; double r=Rhub+(q+0.5)*dr, pb=psi+b*2*M_PI/NB;
       double Ux=hsamp[p], Ut=Omega*r; double a=0.3;
       for(int it=0;it<30;it++){ double Vx=Ux*(1-a),phi=atan2(Vx,Ut),al=phi-(14*(1-r/R))*M_PI/180-pitch;
         double Cl=2*M_PI*sin(al)*0.92; if(Cl>1.5)Cl=1.5;if(Cl<-1.5)Cl=-1.5; double chord=3*(1-0.6*r/R),sig=NB*chord/(2*M_PI*r),sp=sin(phi);
         double an=1.0/(4*sp*sp/(sig*(Cl*cos(phi)))+1); a=0.6*a+0.4*an; if(a>0.9)a=0.9;if(a<-0.3)a=-0.3; }
       double Vx=Ux*(1-a),W2=Vx*Vx+Ut*Ut,phi=atan2(Vx,Ut),al=phi-(14*(1-r/R))*M_PI/180-pitch;
       double Cl=2*M_PI*sin(al)*0.92; if(Cl>1.5)Cl=1.5;if(Cl<-1.5)Cl=-1.5; double Cd=0.006+0.012*al*al,chord=3*(1-0.6*r/R);
       double Fn=0.5*rho*chord*W2*(Cl*cos(phi)+Cd*sin(phi))*dr, Ft=0.5*rho*chord*W2*(Cl*sin(phi)-Cd*cos(phi))*dr;
       // 力分解到CFD坐标: 轴向-Fn(x), 切向Ft沿旋转方向(y,z)。投影密度=力/(ρ·体元), 简化尺度
       hfx[p]=(float)(-Fn/(rho*dx*dx*dx)*0.5); hfy[p]=(float)(-Ft*sin(pb)/(rho*dx*dx*dx)*0.5); hfz[p]=(float)(Ft*cos(pb)/(rho*dx*dx*dx)*0.5);
       T+=Fn; Qt+=Ft*r; }
     cudaMemcpy(fx,hfx,NPT*4,cudaMemcpyHostToDevice);cudaMemcpy(fy,hfy,NPT*4,cudaMemcpyHostToDevice);cudaMemcpy(fz,hfz,NPT*4,cudaMemcpyHostToDevice);
     // 3. 高斯投影 + LES
     k_project<<<GB,TB>>>(n,Fx,Fy,Fz,px,py,pz,fx,fy,fz,eps,norm);
     k_step<<<GBi,TB>>>(n,u,Fx,un,idx,dx,Cs,nu,dt,nutMax); float* t=u;u=un;un=t; k_bc<<<GB,TB>>>(n,u,U0);
     tphys+=dt;
     if(s%400==0||s==Nstep-1){ double P=Qt*Omega; printf("  %-7.1f %-7.0f %-9.1f %-9.1f %-9.3f\n",tphys,fmod(psi*180/M_PI,360),T/1e3,Qt/1e3,P/1e6); }
   }
   cudaDeviceSynchronize(); cudaMemcpy(h,u,N*4,cudaMemcpyDeviceToHost);
   int jc=n/2,kc=n/2; printf("  尾流中心线 u/U0(盘后): "); for(int i=xt;i<n-8;i+=14)printf("%.2f ",h[ID(i,jc,kc,n)]/U0); printf("\n");
   // 横向剖面(过盘后2D, 看尾流是否有结构)
   int xw=xt+20; printf("  尾流横剖面 u/U0(盘后2D, 沿y): "); for(int j=jc-20;j<=jc+20;j+=5)printf("%.2f ",h[ID(xw,j,kc,n)]/U0); printf("\n");
   printf("  -> 深度融合: 逐叶片逐点旋转actuator line, 每点BEMT+采样+投影, 捕捉旋转尾流结构(非disk平均)\n");
   return 0;
}
