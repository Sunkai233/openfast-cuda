// adk_sowfa_actuator.cu — SOWFA 风电场 LES 高保真尾流: Actuator Line Model(ALM)高斯力投影 + GPU。
// 把风机叶片 actuator points 的气动力 F_i 用 3D 各向同性高斯核投影到 CFD 网格作体力源(动量方程源项):
//   F_body(x) = Σ_i F_i · (1/(ε³·π^1.5)) · exp(-(|x-x_i|/ε)²)
// 这是 SOWFA 耦合 OpenFAST 的核心。GPU 关键: ncell(百万网格)×npt(数百actuator)的 compute-bound(exp)运算。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>
template<typename T> __device__ __host__ void proj_cell(int c,int npt,const T* cx,const T* cy,const T* cz,
   const T* px,const T* py,const T* pz,const T* fx,const T* fy,const T* fz,T eps,T norm,T* Fx,T* Fy,T* Fz){
   T ix=cx[c],iy=cy[c],iz=cz[c], ax=0,ay=0,az=0, ie2=T(1)/(eps*eps);
   for(int i=0;i<npt;i++){
      T dx=ix-px[i],dy=iy-py[i],dz=iz-pz[i];
      T g=norm*exp(-(dx*dx+dy*dy+dz*dz)*ie2);
      ax+=fx[i]*g; ay+=fy[i]*g; az+=fz[i]*g;
   }
   Fx[c]=ax; Fy[c]=ay; Fz[c]=az;
}
template<typename T> __global__ void k_proj(int ncell,int npt,const T* cx,const T* cy,const T* cz,
   const T* px,const T* py,const T* pz,const T* fx,const T* fy,const T* fz,T eps,T norm,T* Fx,T* Fy,T* Fz){
   int c=blockIdx.x*blockDim.x+threadIdx.x; if(c<ncell) proj_cell(c,npt,cx,cy,cz,px,py,pz,fx,fy,fz,eps,norm,Fx,Fy,Fz);
}
int main(){
   int ncell=1<<20, npt=192;              // ~100万CFD网格单元, 3叶片×64 actuator points
   double eps=5.0, PI=3.141592653589793;
   double norm=1.0/(eps*eps*eps*pow(PI,1.5));
   // 网格点 + actuator点 + 力(double & float)
   double *cx=new double[ncell],*cy=new double[ncell],*cz=new double[ncell];
   double *px=new double[npt],*py=new double[npt],*pz=new double[npt],*fx=new double[npt],*fy=new double[npt],*fz=new double[npt];
   float *cxf=new float[ncell],*cyf=new float[ncell],*czf=new float[ncell];
   float *pxf=new float[npt],*pyf=new float[npt],*pzf=new float[npt],*fxf=new float[npt],*fyf=new float[npt],*fzf=new float[npt];
   unsigned s=7; auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>9)&0xffff)/65536.0; };
   for(int c=0;c<ncell;c++){ cx[c]=200*rnd();cy[c]=200*rnd();cz[c]=150*rnd(); cxf[c]=cx[c];cyf[c]=cy[c];czf[c]=cz[c]; }
   for(int i=0;i<npt;i++){ px[i]=80+40*rnd();py[i]=100;pz[i]=30+90*rnd(); fx[i]=-1000*rnd();fy[i]=200*rnd();fz[i]=100*rnd();
      pxf[i]=px[i];pyf[i]=py[i];pzf[i]=pz[i];fxf[i]=fx[i];fyf[i]=fy[i];fzf[i]=fz[i]; }
   // 验证: GPU double vs CPU(前8个网格)
   double *FxC=new double[8],*FyC=new double[8],*FzC=new double[8];
   for(int c=0;c<8;c++) proj_cell(c,npt,cx,cy,cz,px,py,pz,fx,fy,fz,eps,norm,FxC,FyC,FzC);
   auto up=[&](auto*h,size_t n){ typedef typename std::remove_pointer<decltype(h)>::type T; T*d; cudaMalloc(&d,n*sizeof(T)); cudaMemcpy(d,h,n*sizeof(T),cudaMemcpyHostToDevice); return d; };
   double *dcx=up(cx,ncell),*dcy=up(cy,ncell),*dcz=up(cz,ncell),*dpx=up(px,npt),*dpy=up(py,npt),*dpz=up(pz,npt),*dfx=up(fx,npt),*dfy=up(fy,npt),*dfz=up(fz,npt);
   double *dFx,*dFy,*dFz; cudaMalloc(&dFx,ncell*8);cudaMalloc(&dFy,ncell*8);cudaMalloc(&dFz,ncell*8);
   float *fcx=up(cxf,ncell),*fcy=up(cyf,ncell),*fcz=up(czf,ncell),*fpx=up(pxf,npt),*fpy=up(pyf,npt),*fpz=up(pzf,npt),*ffx=up(fxf,npt),*ffy=up(fyf,npt),*ffz=up(fzf,npt);
   float *fFx,*fFy,*fFz; cudaMalloc(&fFx,ncell*4);cudaMalloc(&fFy,ncell*4);cudaMalloc(&fFz,ncell*4);
   int TB=256,GB=(ncell+TB-1)/TB;
   auto bench=[&](bool dbl){
      auto t0=std::chrono::high_resolution_clock::now(); int R=20;
      for(int r=0;r<R;r++){ if(dbl) k_proj<double><<<GB,TB>>>(ncell,npt,dcx,dcy,dcz,dpx,dpy,dpz,dfx,dfy,dfz,eps,norm,dFx,dFy,dFz);
                            else    k_proj<float><<<GB,TB>>>(ncell,npt,fcx,fcy,fcz,fpx,fpy,fpz,ffx,ffy,ffz,(float)eps,(float)norm,fFx,fFy,fFz); }
      cudaDeviceSynchronize(); auto t1=std::chrono::high_resolution_clock::now();
      return std::chrono::duration<double,std::milli>(t1-t0).count()/R; };
   k_proj<double><<<GB,TB>>>(ncell,npt,dcx,dcy,dcz,dpx,dpy,dpz,dfx,dfy,dfz,eps,norm,dFx,dFy,dFz); cudaDeviceSynchronize();
   double *gpuFx=new double[8]; cudaMemcpy(gpuFx,dFx,8*8,cudaMemcpyDeviceToHost);
   double maxd=0; for(int c=0;c<8;c++) maxd=fmax(maxd,fabs(gpuFx[c]-FxC[c]));
   printf("=== SOWFA ALM 高斯力投影 (%d CFD网格 × %d actuator点) ===\n",ncell,npt);
   printf("  GPU(double) vs CPU 验证: 最大差 %.2e (前8网格Fx)\n",maxd);
   double md=bench(true), mf=bench(false);
   printf("  GPU 批量投影: DOUBLE %.3f ms / FLOAT %.3f ms / float加速 %.2fx\n",md,mf,md/mf);
   printf("  吞吐: %.1f 亿 网格×点 评估/秒 (float)\n", (double)ncell*npt/(mf/1000.0)/1e8);
   printf("  -> SOWFA高保真尾流: LES网格百万级×actuator投影, GPU是可行性关键(CPU不可承受)\n");
   return 0;
}
