// BEMT 诱导 + UA HGM deriv 的 GPU 批量化: 大批量(参数扫描/多机/多工况)CPU 串行 vs GPU 并行 + 数值对比
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define PI 3.14159265358979323846
__device__ __host__ inline bool eqrn(double a,double b){ const double T=100.0*2.220446049250313e-16/2.0; double f=fmax(fabs(a+b),1.0); return fabs(a-b)<=f*T; }
__device__ __host__ inline double fsign(double a,double b){ return b>=0.0?fabs(a):-fabs(a); }
__device__ __host__ inline double a2pi(double bef,double val){ const double T2=6.283185307179586,P=3.141592653589793; while(val-bef>P)val-=T2; while(bef-val>P)val+=T2; return val; }
// BEMT 诱导(= adk_bemt_induction 核心)
__device__ __host__ void bemt(double phi,double Vx,double Vy,double r,double chord,double Cl,double Cd,double hlc,double tlc,int B,
    double&Cxo,double&Cyo,double&Fo,double&ao,double&apo){
    const double TwoByPi=2.0/PI, IndLim=1e6;
    double sphi=sin(phi),cphi=cos(phi);
    double Cx=Cl*cphi+Cd*sphi, Cy=Cl*sphi-Cd*cphi;
    double sa=fabs(sphi),Ft=1,Fh=1;
    if(sa>0){Ft=TwoByPi*acos(fmin(1.0,exp(-tlc/sa)));Fh=TwoByPi*acos(fmin(1.0,exp(-hlc/sa)));}
    double F=fmax(Ft*Fh,1e-4); double sp=(double)B*chord/(2.0*PI*r); double k=sp*Cx/4.0/F/sphi/sphi;
    bool mom=(phi>0&&Vx>=0)||(phi<0&&Vx<0); double a;
    if(mom){ if(k<=2.0/3.0){ if(eqrn(k,-1.0))a=-fsign(IndLim,1.0+k); else a=k/(1.0+k);} else{double t=2*F*k,g1=t-(10.0/9-F),g2=t-(4.0/3-F)*F,g3=t-(25.0/9-2*F); a=(fabs(g3)<1e-6)?1-0.5/sqrt(g2):(g1-sqrt(fabs(g2)))/g3;} }
    else{ if(eqrn(k,1.0))a=IndLim; else a=k/(k-1.0); }
    double kp=0,ap=0;
    if(eqrn(cphi,0.0)){ap=-1;kp=fsign(IndLim,Cy*sphi)*fsign(1.0,Vx);} else{kp=sp*Cy/(4*F*sphi*cphi); if(Vx<0)kp=-kp; ap=eqrn(kp,1.0)?fsign(IndLim,1.0-kp):kp/(1.0-kp);}
    Cxo=Cx;Cyo=Cy;Fo=F;ao=a;apo=ap;
}
// UA HGM deriv(= adk_ua_hgm_deriv)
__device__ __host__ void uader(double x1,double x2,double x3,double x4,double a34,double aE,double Tu,double TuOm,double Tp,double Tf0,
    double b1,double b2,double A1,double A2,double cla,double a0,double fsaF, double&d1,double&d2,double&d3,double&d4,double&d5){
    double a1=(fabs(A1)>1e-10)?a2pi(x1/A1,a34):a34; d1=-b1/Tu*x1+b1*A1/Tu*a1;
    double a2=(fabs(A2)>1e-10)?a2pi(x2/A2,a34):a34; d2=-b2/Tu*x2+b2*A2/Tu*a2;
    double aE1=a2pi(a0,aE); double Clp=cla*(aE1-a0)+PI*TuOm; d3=(Clp-x3)/Tp; d4=(fsaF-x4)/Tf0; d5=0;
}
__global__ void kb(int n,const double*in,double*out){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return; const double*p=&in[i*6];
    double Cx,Cy,F,a,ap; bemt(p[0],p[1],p[2],p[3],p[4],p[5],0.01,0.05,0.05,3,Cx,Cy,F,a,ap);
    double*o=&out[i*5]; o[0]=Cx;o[1]=Cy;o[2]=F;o[3]=a;o[4]=ap; }
__global__ void ku(int n,const double*in,double*out){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return; const double*p=&in[i*4];
    double d1,d2,d3,d4,d5; uader(p[0],p[1],p[2],p[3],p[0]*0.9,p[0],0.3,0.1,0.2,0.5,2*PI,0.05,0.3,0.7,0.1,p[1],0.4, d1,d2,d3,d4,d5);
    double*o=&out[i*5]; o[0]=d1;o[1]=d2;o[2]=d3;o[3]=d4;o[4]=d5; }
#define CK(x){cudaError_t e=(x);if(e){printf("CUDA err %s\n",cudaGetErrorString(e));exit(1);}}
int main(){
    cudaEvent_t a,b; CK(cudaEventCreate(&a));CK(cudaEventCreate(&b)); float tc,tg;
    unsigned s=999; auto rnd=[&](){ s=s*1103515245+12345; return ((s>>16)&0x7fff)/32768.0; };
    for(int N : {100000, 1000000, 8000000}){
        printf("\n===== 批量 N=%d case(参数扫描/多机/多工况)=====\n",N);
        // BEMT
        { std::vector<double> in(6*N),oc(5*N),og(5*N);
          for(int i=0;i<N;i++){ in[i*6+0]=0.05+rnd()*0.5; in[i*6+1]=5+rnd()*15; in[i*6+2]=20+rnd()*60; in[i*6+3]=5+rnd()*60; in[i*6+4]=1+rnd()*4; in[i*6+5]=0.3+rnd()*1.2; }
          cudaEventRecord(a); for(int i=0;i<N;i++){double Cx,Cy,F,aa,ap; bemt(in[i*6],in[i*6+1],in[i*6+2],in[i*6+3],in[i*6+4],in[i*6+5],0.01,0.05,0.05,3,Cx,Cy,F,aa,ap); oc[i*5]=Cx;oc[i*5+1]=Cy;oc[i*5+2]=F;oc[i*5+3]=aa;oc[i*5+4]=ap;} cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tc,a,b);
          double*di,*do_; CK(cudaMalloc(&di,6*N*8));CK(cudaMalloc(&do_,5*N*8)); CK(cudaMemcpy(di,in.data(),6*N*8,cudaMemcpyHostToDevice));
          kb<<<(N+255)/256,256>>>(N,di,do_);CK(cudaDeviceSynchronize());
          cudaEventRecord(a); for(int r=0;r<10;r++) kb<<<(N+255)/256,256>>>(N,di,do_); cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tg,a,b);tg/=10;
          CK(cudaMemcpy(og.data(),do_,5*N*8,cudaMemcpyDeviceToHost)); double e=0; for(int i=0;i<5*N;i++){double x=fabs(oc[i]-og[i]);if(x>e)e=x;}
          printf("  BEMT 诱导: CPU %.1fms  GPU %.2fms  加速 %.0fx  误差%.1e\n",tc,tg,tc/tg,e); cudaFree(di);cudaFree(do_); }
        // UA deriv
        { std::vector<double> in(4*N),oc(5*N),og(5*N);
          for(int i=0;i<N;i++){ in[i*4+0]=0.1+rnd()*0.3; in[i*4+1]=0.05+rnd()*0.4; in[i*4+2]=0.5+rnd()*1.5; in[i*4+3]=0.3+rnd()*0.6; }
          cudaEventRecord(a); for(int i=0;i<N;i++){double d1,d2,d3,d4,d5; uader(in[i*4],in[i*4+1],in[i*4+2],in[i*4+3],in[i*4]*0.9,in[i*4],0.3,0.1,0.2,0.5,2*PI,0.05,0.3,0.7,0.1,in[i*4+1],0.4,d1,d2,d3,d4,d5); oc[i*5]=d1;oc[i*5+1]=d2;oc[i*5+2]=d3;oc[i*5+3]=d4;oc[i*5+4]=d5;} cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tc,a,b);
          double*di,*do_; CK(cudaMalloc(&di,4*N*8));CK(cudaMalloc(&do_,5*N*8)); CK(cudaMemcpy(di,in.data(),4*N*8,cudaMemcpyHostToDevice));
          ku<<<(N+255)/256,256>>>(N,di,do_);CK(cudaDeviceSynchronize());
          cudaEventRecord(a); for(int r=0;r<10;r++) ku<<<(N+255)/256,256>>>(N,di,do_); cudaEventRecord(b);CK(cudaEventSynchronize(b));cudaEventElapsedTime(&tg,a,b);tg/=10;
          CK(cudaMemcpy(og.data(),do_,5*N*8,cudaMemcpyDeviceToHost)); double e=0; for(int i=0;i<5*N;i++){double x=fabs(oc[i]-og[i]);if(x>e)e=x;}
          printf("  UA   deriv: CPU %.1fms  GPU %.2fms  加速 %.0fx  误差%.1e\n",tc,tg,tc/tg,e); cudaFree(di);cudaFree(do_); }
    }
    return 0;
}
