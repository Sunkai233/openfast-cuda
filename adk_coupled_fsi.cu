// adk_coupled_fsi.cu — OpenFAST × SOWFA 最深度融合: 流固耦合FSI (Actuator Line + 弹性叶片 + LES)。
// 真FSI三向耦合: 气动力(BEMT逐点) → 叶片挥舞变形(BeamDyn简化第一挥舞模态动力学 mδ''+cδ'+kδ=M_aero) → actuator点沿风向位移δ·φ(r) → 改变盘面投影+局部气动 → 反馈。
// 比纯actuator line再深: 叶片是弹性的(会变形), 这是气动-结构-尾流的完整流固耦合, 对应OpenFAST的AeroDyn×BeamDyn×SOWFA。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
#define ID(i,j,k,n) ((size_t)(i)+(size_t)(n)*((size_t)(j)+(size_t)(n)*(size_t)(k)))
#define NB 3
#define NP 16
#define NPT (NB*NP)
__global__ void k_project(int n,float* Fx,const float* px,const float* py,const float* pz,const float* fx,float eps,float norm){
   int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z*blockDim.z+threadIdx.z;
   if(i>=n||j>=n||k>=n)return; size_t c=ID(i,j,k,n); float ax=0,ie2=1.0f/(eps*eps);
   for(int p=0;p<NPT;p++){ float dx=i-px[p],dy=j-py[p],dz=k-pz[p]; ax+=fx[p]*norm*expf(-(dx*dx+dy*dy+dz*dz)*ie2); } Fx[c]=ax; }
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
__global__ void k_sample(int n,const float* u,const float* px,const float* py,const float* pz,float* samp){
   int p=blockIdx.x*blockDim.x+threadIdx.x; if(p>=NPT)return;
   int i=max(1,min(n-2,(int)(px[p]+0.5f))),j=max(1,min(n-2,(int)(py[p]+0.5f))),k=max(1,min(n-2,(int)(pz[p]+0.5f))); samp[p]=u[ID(i,j,k,n)]; }
int main(){
   int n=128; size_t N=(size_t)n*n*n; float U0=11,dx=4,idx=1.0f/dx,Cs=0.16f,nu=1.5e-5f,dt=0.02f,nutMax=2.0f;
   int xt=30; float c0=n/2.0f; double R=63,Rhub=2,Omega=1.27,rho=1.225,pitch=0.0;
   float eps=2.5f, norm=1.0f/(eps*eps*eps*powf(3.14159f,1.5f));
   // BeamDyn简化: 第一挥舞模态 m_eff δ'' + c δ' + k δ = M_aero. NREL-5MW叶片: 一阶挥舞~0.7Hz, ζ~0.5%
   double f1=0.7, w1=2*M_PI*f1, meff=1.0e4, kf=meff*w1*w1, cf=2*0.005*sqrt(kf*meff);  // 模态质量/刚度/阻尼
   double delta[NB]={0,0,0}, ddelta[NB]={0,0,0};                                        // 各叶片叶尖挥舞挠度+速度
   float *u,*un,*Fx; cudaMalloc(&u,N*4);cudaMalloc(&un,N*4);cudaMalloc(&Fx,N*4);
   float* h=new float[N]; for(size_t c=0;c<N;c++)h[c]=U0; cudaMemcpy(u,h,N*4,cudaMemcpyHostToDevice);cudaMemcpy(un,h,N*4,cudaMemcpyHostToDevice);
   float *px,*py,*pz,*fx,*samp; for(float**q:{&px,&py,&pz,&fx,&samp})cudaMalloc(q,NPT*4);
   float hpx[NPT],hpy[NPT],hpz[NPT],hfx[NPT],hs[NPT];
   dim3 TB(8,8,4),GB((n+7)/8,(n+7)/8,(n+3)/4),GBi((n-2+7)/8,(n-2+7)/8,(n-2+3)/4);
   double dr=(R-Rhub)/NP;
   printf("=== OpenFAST × SOWFA 最深度融合: 流固耦合FSI (Actuator Line + 弹性叶片挥舞 + LES) ===\n");
   printf("  来流%.0fm/s R=%.0fm Ω=%.2f, 叶片一阶挥舞 f1=%.1fHz, %d叶片×%d点\n",U0,R,Omega,f1,NB,NP);
   printf("  %-7s %-7s %-10s %-10s %-10s %-9s\n","t(s)","ψ(deg)","叶尖挠度m","推力kN","功率MW","挠度3叶片");
   int Nstep=2500; double tphys=0;
   for(int s=0;s<Nstep;s++){
     double psi=Omega*tphys;
     // 1. actuator点位置(旋转 + 弹性挥舞位移: x方向偏移 δ_b·φ(r), φ=(r/R)²模态形状)
     for(int b=0;b<NB;b++)for(int q=0;q<NP;q++){ int p=b*NP+q; double r=Rhub+(q+0.5)*dr, pb=psi+b*2*M_PI/NB, phi_m=(r/R)*(r/R);
       hpx[p]=xt+(float)(delta[b]*phi_m/dx); hpy[p]=c0+(float)(r/dx*cos(pb)); hpz[p]=c0+(float)(r/dx*sin(pb)); }   // ★叶片变形→点沿风向移动
     cudaMemcpy(px,hpx,NPT*4,cudaMemcpyHostToDevice);cudaMemcpy(py,hpy,NPT*4,cudaMemcpyHostToDevice);cudaMemcpy(pz,hpz,NPT*4,cudaMemcpyHostToDevice);
     k_sample<<<1,NPT>>>(n,u,px,py,pz,samp); cudaMemcpy(hs,samp,NPT*4,cudaMemcpyDeviceToHost);
     // 2. 逐点BEMT气动力 + 累积各叶片挥舞力矩
     double T=0,Qt=0,Maero[NB]={0,0,0};
     for(int b=0;b<NB;b++)for(int q=0;q<NP;q++){ int p=b*NP+q; double r=Rhub+(q+0.5)*dr, phi_m=(r/R)*(r/R);
       double Ux=hs[p]-ddelta[b]*phi_m, Ut=Omega*r, a=0.3;                                                       // ★相对风速含叶片挥舞速度(气弹反馈)
       for(int it=0;it<25;it++){ double Vx=Ux*(1-a),ph=atan2(Vx,Ut),al=ph-(14*(1-r/R))*M_PI/180-pitch;
         double Cl=2*M_PI*sin(al)*0.92; if(Cl>1.5)Cl=1.5;if(Cl<-1.5)Cl=-1.5; double chord=3*(1-0.6*r/R),sig=NB*chord/(2*M_PI*r),sp=sin(ph);
         double an=1.0/(4*sp*sp/(sig*Cl*cos(ph))+1); a=0.6*a+0.4*an; if(a>0.9)a=0.9;if(a<-0.3)a=-0.3; }
       double Vx=Ux*(1-a),W2=Vx*Vx+Ut*Ut,ph=atan2(Vx,Ut),al=ph-(14*(1-r/R))*M_PI/180-pitch;
       double Cl=2*M_PI*sin(al)*0.92; if(Cl>1.5)Cl=1.5;if(Cl<-1.5)Cl=-1.5; double Cd=0.006+0.012*al*al,chord=3*(1-0.6*r/R);
       double Fn=0.5*rho*chord*W2*(Cl*cos(ph)+Cd*sin(ph))*dr, Ft=0.5*rho*chord*W2*(Cl*sin(ph)-Cd*cos(ph))*dr;
       hfx[p]=(float)(-Fn/(rho*dx*dx*dx)*0.5); T+=Fn; Qt+=Ft*r; Maero[b]+=Fn*phi_m;                               // 挥舞力矩=Σ Fn·φ(r)
     }
     cudaMemcpy(fx,hfx,NPT*4,cudaMemcpyHostToDevice);
     // 3. BeamDyn简化: 各叶片挥舞模态动力学 meff δ'' + cf δ' + kf δ = Maero (Newmark/显式)
     for(int b=0;b<NB;b++){ double acc=(Maero[b]-cf*ddelta[b]-kf*delta[b])/meff; ddelta[b]+=acc*dt; delta[b]+=ddelta[b]*dt; }
     // 4. 投影 + LES
     k_project<<<GB,TB>>>(n,Fx,px,py,pz,fx,eps,norm); k_step<<<GBi,TB>>>(n,u,Fx,un,idx,dx,Cs,nu,dt,nutMax);
     float* t=u;u=un;un=t; k_bc<<<GB,TB>>>(n,u,U0); tphys+=dt;
     if(s%400==0||s==Nstep-1){ double P=Qt*Omega; printf("  %-7.1f %-7.0f %-10.3f %-10.1f %-10.3f [%.2f %.2f %.2f]\n",tphys,fmod(psi*180/M_PI,360),delta[0],T/1e3,P/1e6,delta[0],delta[1],delta[2]); }
   }
   cudaDeviceSynchronize();
   printf("  -> 最深度融合FSI: 气动力→叶片挥舞变形(δ)→actuator点位移→气动反馈, 气动-结构-尾流三向耦合(AeroDyn×BeamDyn×SOWFA)\n");
   return 0;
}
