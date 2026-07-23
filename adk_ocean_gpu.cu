// adk_ocean_gpu.cu — 海洋/漂浮模块 GPU + 可微:
//  (1) GPU 批量 Morison 拖曳力(多杆件×多场景并行, double/float benchmark; 场景=波浪载荷不确定性量化/海况扫描)
//  (2) 可微 Catenary 悬链线: 隐式微分算系泊张力 HF 对缆重 W 的梯度 dHF/dW(系泊设计优化), vs 有限差分验证。
//      隐式微分: 收敛时 E(HF,VF;W)=0 -> J·d(HF,VF)/dW = -dE/dW, 不 unroll 牛顿迭代。呼应可微非线性求解器论文。
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>

template<typename T> __device__ __host__ void morison_drag(const T* vrel,const T* Ak,const T* kkt,const T* k,
   T Cd,T AxCd,T WtrDens,T RMG,T dRdl_p, T* f){
   T vec[3]; for(int i=0;i<3;i++) vec[i]=Ak[i]*vrel[0]+Ak[i+3]*vrel[1]+Ak[i+6]*vrel[2];
   T vn=sqrt(vec[0]*vec[0]+vec[1]*vec[1]+vec[2]*vec[2]);
   T kv=k[0]*vrel[0]+k[1]*vrel[1]+k[2]*vrel[2];
   T kktv[3]; for(int i=0;i<3;i++) kktv[i]=kkt[i]*vrel[0]+kkt[i+3]*vrel[1]+kkt[i+6]*vrel[2];
   T cr=Cd*WtrDens*RMG*vn, ca=T(0.5)*AxCd*WtrDens*T(3.141592653589793)*RMG*dRdl_p*fabs(kv);
   for(int i=0;i<3;i++) f[i]=cr*vec[i]+ca*kktv[i];
}
template<typename T> __global__ void batch_drag(int n,const T* V,const T* AK,const T* KKT,const T* K,
   const T* CD,const T* AXCD,T rho,const T* RMG,const T* DR,T* F){
   int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
   morison_drag(V+i*3,AK+i*9,KKT+i*9,K+i*3,CD[i],AXCD[i],rho,RMG[i],DR[i],F+i*3);
}

// ---- Catenary: 收敛解 + 收敛雅可比(全悬空主分支, CB<0) ----
static void cat_resid(double HF,double VF,double XF,double ZF,double L,double EA,double W,
   double* EXF,double* EZF,double* J){   // J = [dXFdHF dXFdVF; dZFdHF dZFdVF]
   double WL=W*L, LOvrEA=L/EA, VFMinWL=VF-WL, HFOvrW=HF/W;
   double VFOvrHF=VF/HF, VFMinWLOvrHF=VFMinWL/HF;
   double a2=VFOvrHF*VFOvrHF, b2=VFMinWLOvrHF*VFMinWLOvrHF;
   double S1=sqrt(1.0+a2), S2=sqrt(1.0+b2);
   *EXF=(log(VFOvrHF+S1)-log(VFMinWLOvrHF+S2))*HFOvrW + LOvrEA*HF - XF;
   *EZF=(S1-S2)*HFOvrW + LOvrEA*(VF-0.5*WL) - ZF;
   J[0]=(log(VFOvrHF+S1)-log(VFMinWLOvrHF+S2))/W
       -((VFOvrHF+a2/S1)/(VFOvrHF+S1)-(VFMinWLOvrHF+b2/S2)/(VFMinWLOvrHF+S2))/W + LOvrEA;        // dXFdHF
   J[1]=((1.0+VFOvrHF/S1)/(VFOvrHF+S1)-(1.0+VFMinWLOvrHF/S2)/(VFMinWLOvrHF+S2))/W;               // dXFdVF
   J[2]=(S1-S2)/W - (a2/S1-b2/S2)/W;                                                             // dZFdHF
   J[3]=(VFOvrHF/S1-VFMinWLOvrHF/S2)/W + LOvrEA;                                                 // dZFdVF
}
static void cat_solve(double XF,double ZF,double L,double EA,double W,double Tol,
   double* HFo,double* VFo,double* J){
   double XF2=XF*XF,ZF2=ZF*ZF,Lam0;
   if(L<=sqrt(XF2+ZF2)) Lam0=0.2; else Lam0=sqrt(3.0*((L*L-ZF2)/XF2-1.0));
   double HF=fabs(0.5*W*XF/Lam0),VF=0.5*W*(ZF/tanh(Lam0)+L);
   int MaxIter=(int)(1.0/Tol); HF=fmax(HF,Tol);
   int I=1; double EXF,EZF,Jl[4];
   while(true){
      cat_resid(HF,VF,XF,ZF,L,EA,W,&EXF,&EZF,Jl);
      double DET=Jl[0]*Jl[3]-Jl[1]*Jl[2];
      double dHF=(-Jl[3]*EXF+Jl[1]*EZF)/DET, dVF=(Jl[2]*EXF-Jl[0]*EZF)/DET;
      dHF*= (1.0-Tol*I); dVF*=(1.0-Tol*I); dHF=fmax(dHF,(Tol-1.0)*HF);
      if(fabs(dHF)<=fabs(Tol*HF)&&fabs(dVF)<=fabs(Tol*VF)) break;
      if(I>=MaxIter) break;
      HF+=dHF; VF+=dVF; I++;
   }
   *HFo=HF; *VFo=VF; for(int i=0;i<4;i++) J[i]=Jl[i];
}

int main(){
   // ---------- 1) GPU 批量 Morison 拖曳力 benchmark ----------
   int n=1<<20; size_t b3=n*3,b9=n*9;
   double *V=new double[b3],*AK=new double[b9],*KKT=new double[b9],*K=new double[b3],
          *CD=new double[n],*AXCD=new double[n],*RMG=new double[n],*DR=new double[n],*F=new double[b3];
   float *Vf=new float[b3],*AKf=new float[b9],*KKTf=new float[b9],*Kf=new float[b3],
         *CDf=new float[n],*AXCDf=new float[n],*RMGf=new float[n],*DRf=new float[n];
   unsigned s=99;
   auto rnd=[&](){ s=s*1103515245u+12345u; return ((s>>9)&0xffff)/65536.0-0.5; };
   for(int i=0;i<n;i++){
      double k3[3]={0.3+rnd(),0.2+rnd(),1.0}; double nn=sqrt(k3[0]*k3[0]+k3[1]*k3[1]+k3[2]*k3[2]);
      for(int q=0;q<3;q++){ k3[q]/=nn; K[i*3+q]=k3[q]; V[i*3+q]=rnd()*2.0; }
      for(int a=0;a<3;a++)for(int b=0;b<3;b++){ KKT[i*9+a+b*3]=k3[a]*k3[b]; AK[i*9+a+b*3]=(a==b?1.0:0.0)-k3[a]*k3[b]; }
      CD[i]=1.0; AXCD[i]=0.5; RMG[i]=3.0; DR[i]=0.05;
      for(int q=0;q<3;q++){Vf[i*3+q]=V[i*3+q];Kf[i*3+q]=K[i*3+q];}
      for(int q=0;q<9;q++){AKf[i*9+q]=AK[i*9+q];KKTf[i*9+q]=KKT[i*9+q];}
      CDf[i]=1;AXCDf[i]=0.5;RMGf[i]=3;DRf[i]=0.05;
   }
   auto bench=[&](auto*hV,auto*hAK,auto*hKKT,auto*hK,auto*hCD,auto*hAX,auto*hRMG,auto*hDR,const char*tag){
      typedef typename std::remove_pointer<decltype(hV)>::type T;
      T *dV,*dAK,*dKKT,*dK,*dCD,*dAX,*dRMG,*dDR,*dF;
      cudaMalloc(&dV,b3*sizeof(T));cudaMalloc(&dAK,b9*sizeof(T));cudaMalloc(&dKKT,b9*sizeof(T));cudaMalloc(&dK,b3*sizeof(T));
      cudaMalloc(&dCD,n*sizeof(T));cudaMalloc(&dAX,n*sizeof(T));cudaMalloc(&dRMG,n*sizeof(T));cudaMalloc(&dDR,n*sizeof(T));cudaMalloc(&dF,b3*sizeof(T));
      cudaMemcpy(dV,hV,b3*sizeof(T),cudaMemcpyHostToDevice);cudaMemcpy(dAK,hAK,b9*sizeof(T),cudaMemcpyHostToDevice);
      cudaMemcpy(dKKT,hKKT,b9*sizeof(T),cudaMemcpyHostToDevice);cudaMemcpy(dK,hK,b3*sizeof(T),cudaMemcpyHostToDevice);
      cudaMemcpy(dCD,hCD,n*sizeof(T),cudaMemcpyHostToDevice);cudaMemcpy(dAX,hAX,n*sizeof(T),cudaMemcpyHostToDevice);
      cudaMemcpy(dRMG,hRMG,n*sizeof(T),cudaMemcpyHostToDevice);cudaMemcpy(dDR,hDR,n*sizeof(T),cudaMemcpyHostToDevice);
      int TB=256,GB=(n+TB-1)/TB; T rho=(T)1025.0;
      batch_drag<T><<<GB,TB>>>(n,dV,dAK,dKKT,dK,dCD,dAX,rho,dRMG,dDR,dF); cudaDeviceSynchronize();
      int reps=50; auto t0=std::chrono::high_resolution_clock::now();
      for(int r=0;r<reps;r++) batch_drag<T><<<GB,TB>>>(n,dV,dAK,dKKT,dK,dCD,dAX,rho,dRMG,dDR,dF);
      cudaDeviceSynchronize(); auto t1=std::chrono::high_resolution_clock::now();
      double ms=std::chrono::duration<double,std::milli>(t1-t0).count()/reps;
      printf("  %-7s 批量 %d Morison拖曳: %.3f ms/次\n",tag,n,ms);
      cudaFree(dV);cudaFree(dAK);cudaFree(dKKT);cudaFree(dK);cudaFree(dCD);cudaFree(dAX);cudaFree(dRMG);cudaFree(dDR);cudaFree(dF);
      return ms;
   };
   printf("=== 海洋: Morison 拖曳力 GPU 批量 benchmark (RTX5090) ===\n");
   double md=bench(V,AK,KKT,K,CD,AXCD,RMG,DR,"DOUBLE"), mf=bench(Vf,AKf,KKTf,Kf,CDf,AXCDf,RMGf,DRf,"FLOAT");
   printf("  float vs double 加速: %.2fx\n",md/mf);

   // ---------- 2) 可微 Catenary: 隐式微分 dHF/dW vs 有限差分 ----------
   printf("=== 漂浮: Catenary 悬链线可微 dHF/dW (隐式微分 vs 有限差分) ===\n");
   double XF=480,ZF=180,L=490,EA=8e8,W=1000,Tol=1e-5,HF,VF,J[4];
   cat_solve(XF,ZF,L,EA,W,Tol,&HF,&VF,J);
   // 隐式微分: J·[dHF/dW; dVF/dW] = -[dEXF/dW; dEZF/dW] (固定 HF,VF, 扰动 W)
   double hW=1e-2, EXFp,EZFp,EXFm,EZFm,Jd[4];
   cat_resid(HF,VF,XF,ZF,L,EA,W+hW,&EXFp,&EZFp,Jd); cat_resid(HF,VF,XF,ZF,L,EA,W-hW,&EXFm,&EZFm,Jd);
   double dEXFdW=(EXFp-EXFm)/(2*hW), dEZFdW=(EZFp-EZFm)/(2*hW);
   double DET=J[0]*J[3]-J[1]*J[2];
   double dHFdW_imp=(-J[3]*dEXFdW + J[1]*dEZFdW)/DET;   // 隐式微分(不 unroll 迭代)
   // 纯有限差分: 对整个 solver 扰动 W 重解
   double HFp,VFp,HFm,VFm,Jt[4];
   cat_solve(XF,ZF,L,EA,W+hW,Tol,&HFp,&VFp,Jt); cat_solve(XF,ZF,L,EA,W-hW,Tol,&HFm,&VFm,Jt);
   double dHFdW_fd=(HFp-HFm)/(2*hW);
   printf("  收敛 HF=%.4e VF=%.4e\n",HF,VF);
   printf("  dHF/dW 隐式微分 = %.6e   有限差分(重解) = %.6e   相对差 %.2e\n",
          dHFdW_imp,dHFdW_fd,fabs(dHFdW_imp-dHFdW_fd)/fabs(dHFdW_fd));
   printf("  -> 系泊张力对缆重的梯度: 不 unroll 牛顿迭代, 用收敛雅可比一步算出 (系泊设计优化可用)\n");
   return 0;
}
