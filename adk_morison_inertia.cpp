// adk_morison_inertia.cpp — HydroDyn Morison 惯性力(附加质量+Froude-Krylov, 圆柱非MCF)纯 C++ 逐位复现。
// 横向 (Ca+Cp)·ρ·π·RMG²·(Ak·FA) + 轴向附加质量 2·AxCa·ρ·π·RMG²·dRdl·(kkt·FA) + 轴向FK动压 2·FDynP·AxCp·π·RMG·dRdl_pp·k。
// FA=流体加速度, FDynP=动压。与拖曳力(adk_morison_drag)合起来是 Morison 方程主体。ReKi=double, -ffp-contract=off。
#include <cmath>
static const double PI=3.141592653589793;
extern "C" void adk_morison_inertia(const double* FA,double FDynP,const double* Ak,const double* kkt,const double* k,
   double Ca,double Cp,double AxCa,double AxCp,double WtrDens,double RMG,double dRdl_p,double dRdl_pp, double* f_hydro){
   double AkFA[3];  for(int i=0;i<3;i++) AkFA[i] =Ak[i]*FA[0]+Ak[i+3]*FA[1]+Ak[i+6]*FA[2];     // Ak·FA  横向
   double kktFA[3]; for(int i=0;i<3;i++) kktFA[i]=kkt[i]*FA[0]+kkt[i+3]*FA[1]+kkt[i+6]*FA[2];   // kkt·FA 轴向
   double c1=(Ca+Cp)*WtrDens*PI*RMG*RMG;                  // 横向附加质量+FK
   double c2=2.0*AxCa*WtrDens*PI*RMG*RMG*dRdl_p;          // 轴向附加质量
   double c3=2.0*FDynP*AxCp*PI*RMG*dRdl_pp;               // 轴向 FK 动压
   for(int i=0;i<3;i++) f_hydro[i]=c1*AkFA[i]+c2*kktFA[i]+c3*k[i];
}
