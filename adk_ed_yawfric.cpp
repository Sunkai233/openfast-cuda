// adk_ed_yawfric.cpp — ElastoDyn YawFriction(偏航摩擦力矩, YawFrctMod=2)纯 C++ 逐位复现。
// 静摩擦(零速,分零/非零加速)+ 运动时库仑+粘性(全二次/线性化两档)。bit-identical: SIGN=copysign, MIN, EqualRealNos=eqrn。
#include <cmath>
static double fsign(double a,double b){ return copysign(a,b); }
static bool eqrn(double a,double b){ const double Tol=50.0*2.220446049250313e-16;
    double frac=fmax(fabs(a+b),1.0); return fabs(a-b)<=frac*Tol; }
extern "C" double adk_ed_yawfric(double F1,double F2,double F3,double M1,double M2,double Mzz,
   double Omg,double OmgDot,int YawFrctMod,
   double M_CSmax,double M_FCSmax,double M_MCSmax,double M_CD,double M_FCD,double M_MCD,
   double OmgCut,double sig_v,double sig_v2){
   double temp=-1.0, Fs=0.0, Mb=0.0;
   if(YawFrctMod==2){
      temp = fmin(0.0, F3);
      Fs = sqrt(F1*F1+F2*F2);
      Mb = sqrt(M1*M1+M2*M2);
   }
   double YawFriMf;
   if( eqrn(Omg,0.0) ){
      if( eqrn(OmgDot,0.0) ){
         YawFriMf = -fmin( M_CSmax*fabs(temp)+M_FCSmax*Fs+M_MCSmax*Mb, fabs(Mzz) )*fsign(1.0,Mzz);
      } else {
         YawFriMf = -fmin( M_CD*fabs(temp)+M_FCD*Fs+M_MCD*Mb, fabs(Mzz) )*fsign(1.0,Mzz);
      }
   } else {
      double Mf_vis;
      if( fabs(Omg) > OmgCut ){
         Mf_vis = -sig_v*Omg - sig_v2*Omg*fabs(Omg);
      } else {
         Mf_vis = -( sig_v + sig_v2*OmgCut )*Omg;
      }
      YawFriMf = ( M_CD*temp - M_FCD*Fs - M_MCD*Mb )*fsign(1.0,Omg) + Mf_vis;
   }
   return YawFriMf;
}
