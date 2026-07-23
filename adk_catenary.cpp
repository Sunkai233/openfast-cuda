// adk_catenary.cpp — MoorDyn/MAP Catenary 悬链线静态解(全悬空主分支, CB<0)纯 C++ 逐位复现。
// Newton-Raphson 解 2D 超越方程组: 由 fairlead 水平/垂直距离 XF/ZF + 缆长 L + EA + 单位重 W 解 fairlead 张力 HF/VF。
// 牛顿迭代逐位苛刻: 每步浮点精确照搬(左结合, log/sqrt/tanh 同 libm), -ffp-contract=off。呼应可微非线性求解器论文。
#include <cmath>
extern "C" int adk_catenary(double XF,double ZF,double L,double EA,double W,double CB,double Tol,
   double* HF_out,double* VF_out,int* iters){
   double XF2=XF*XF, ZF2=ZF*ZF, Lamda0;
   if(L<=sqrt(XF2+ZF2)) Lamda0=0.2;
   else Lamda0=sqrt(3.0*((L*L-ZF2)/XF2-1.0));
   double HF=fabs(0.5*W*XF/Lamda0);
   double VF=0.5*W*(ZF/tanh(Lamda0)+L);
   double WL=W*L, WEA=W*EA, LOvrEA=L/EA;
   int MaxIter=(int)(1.0/Tol);
   HF=fmax(HF,Tol); XF=fmax(XF,Tol); ZF=fmax(ZF,Tol);
   int I=1; bool FirstIter=true; double dHF=0.0,dVF=0.0;
   while(true){
      double VFMinWL=VF-WL, HFOvrW=HF/W;
      double VFOvrHF=VF/HF, VFMinWLOvrHF=VFMinWL/HF;
      double VFOvrHF2=VFOvrHF*VFOvrHF, VFMinWLOvrHF2=VFMinWLOvrHF*VFMinWLOvrHF;
      double S1=sqrt(1.0+VFOvrHF2), S2=sqrt(1.0+VFMinWLOvrHF2);
      // 全悬空分支(CB<0 或 W<0 或 VFMinWL>0)
      double EXF = (log(VFOvrHF+S1)-log(VFMinWLOvrHF+S2))*HFOvrW + LOvrEA*HF - XF;
      double EZF = (S1-S2)*HFOvrW + LOvrEA*(VF-0.5*WL) - ZF;
      double dXFdHF = (log(VFOvrHF+S1)-log(VFMinWLOvrHF+S2))/W
                    - ((VFOvrHF+VFOvrHF2/S1)/(VFOvrHF+S1)-(VFMinWLOvrHF+VFMinWLOvrHF2/S2)/(VFMinWLOvrHF+S2))/W + LOvrEA;
      double dXFdVF = ((1.0+VFOvrHF/S1)/(VFOvrHF+S1)-(1.0+VFMinWLOvrHF/S2)/(VFMinWLOvrHF+S2))/W;
      double dZFdHF = (S1-S2)/W - (VFOvrHF2/S1-VFMinWLOvrHF2/S2)/W;
      double dZFdVF = (VFOvrHF/S1-VFMinWLOvrHF/S2)/W + LOvrEA;
      double DET = dXFdHF*dZFdVF - dXFdVF*dZFdHF;
      dHF = (-dZFdVF*EXF + dXFdVF*EZF)/DET;
      dVF = ( dZFdHF*EXF - dXFdHF*EZF)/DET;
      dHF = dHF*(1.0-Tol*I);
      dVF = dVF*(1.0-Tol*I);
      dHF = fmax(dHF,(Tol-1.0)*HF);
      if( fabs(dHF)<=fabs(Tol*HF) && fabs(dVF)<=fabs(Tol*VF) ) break;     // 收敛
      else if( I==MaxIter && FirstIter ){                                 // 重启
         XF2=XF*XF; ZF2=ZF*ZF;
         if(L<=sqrt(XF2+ZF2)) Lamda0=0.2; else Lamda0=sqrt(3.0*((L*L-ZF2)/XF2-1.0));
         HF=fmax(fabs(0.5*W*XF/Lamda0),Tol); VF=0.5*W*(ZF/tanh(Lamda0)+L);
         I=0; FirstIter=false; dHF=0.0; dVF=0.0;
      } else if( I==MaxIter && !FirstIter ){ *iters=I; return 1; }        // abort
      HF=HF+dHF; VF=VF+dVF; I=I+1;
   }
   *HF_out=HF; *VF_out=VF; *iters=I; return 0;
}
