// adk_morison_drag.cpp — HydroDyn Morison 拖曳力(横向+轴向, 圆柱)纯 C++ 逐位复现。
// Morison 方程拖曳项: 横向 Cd·ρ·RMG·‖vec‖·vec (vec=Ak·vrel, Ak=I-k⊗k 横向投影);
//                     轴向 0.5·AxCd·ρ·π·RMG·dRdl·|k·vrel|·(kkt·vrel) (kkt=k⊗k 轴向投影)。
// vrel=流体相对结构速度。Ak/kkt 3×3 列优先, k 轴向单位向量。ReKi=double。-ffp-contract=off。
#include <cmath>
static const double PI=3.141592653589793;
extern "C" void adk_morison_drag(const double* vrel,const double* Ak,const double* kkt,const double* k,
   double Cd,double AxCd,double WtrDens,double RMG,double dRdl_p, double* f_hydro){
   double vec[3];  for(int i=0;i<3;i++) vec[i]=Ak[i]*vrel[0]+Ak[i+3]*vrel[1]+Ak[i+6]*vrel[2];   // Ak·vrel
   double vecnorm=sqrt(vec[0]*vec[0]+vec[1]*vec[1]+vec[2]*vec[2]);                                // TwoNorm(vec)
   double kdotv=k[0]*vrel[0]+k[1]*vrel[1]+k[2]*vrel[2];                                           // k·vrel
   double kktv[3]; for(int i=0;i<3;i++) kktv[i]=kkt[i]*vrel[0]+kkt[i+3]*vrel[1]+kkt[i+6]*vrel[2]; // kkt·vrel
   double c_rad=Cd*WtrDens*RMG*vecnorm;                                                          // 横向拖曳标量
   double c_ax =0.5*AxCd*WtrDens*PI*RMG*dRdl_p*fabs(kdotv);                                       // 轴向拖曳标量
   for(int i=0;i<3;i++) f_hydro[i]=c_rad*vec[i] + c_ax*kktv[i];
}
