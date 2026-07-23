// adk_ed_teeter.cpp — ElastoDyn Teeter(跷跷板铰链力矩, TeetMod=1)纯 C++ 逐位复现。
// 四项叠加: 线性弹簧 TeetKMom + 硬停止 TeetSMom + 线性阻尼 TeetDMom + 库仑摩擦 TeetFMom。
// bit-identical 关键: Fortran SIGN(a,b)=copysign(|a|,b); EqualRealNos 用 AeroDyn 验证过的 eqrn(50·ε)。
#include <cmath>
static double fsign(double a,double b){ return copysign(a,b); }           // Fortran SIGN(a,b)
static bool eqrn(double a,double b){ const double Tol=50.0*2.220446049250313e-16;
    double frac=fmax(fabs(a+b),1.0); return fabs(a-b)<=frac*Tol; }          // NWTC EqualRealNos
extern "C" double adk_ed_teeter(double TeetDef,double TeetRate,
   double TeetSStP,double TeetSSSp,double TeetHStP,double TeetHSSp,
   double TeetDmpP,double TeetDmp,double TeetCDmp){
   double AbsDef = fabs(TeetDef);
   // 线性弹簧
   double SprgDef = AbsDef - TeetSStP;
   double TeetKMom = (SprgDef>0.0) ? -fsign(SprgDef*TeetSSSp, TeetDef) : 0.0;
   // 硬停止
   double StopDef = AbsDef - TeetHStP;
   double TeetSMom = (StopDef>0.0) ? -TeetHSSp*fsign(StopDef, TeetDef) : 0.0;
   // 线性阻尼
   double TeetDMom = (fabs(TeetDef)>TeetDmpP) ? -TeetDmp*TeetRate : 0.0;
   // 库仑摩擦(仅 TeetRate==0)
   double TeetFMom = (!eqrn(TeetRate,0.0)) ? 0.0 : -fsign(TeetCDmp, TeetRate);
   return TeetSMom + TeetDMom + TeetKMom + TeetFMom;
}
