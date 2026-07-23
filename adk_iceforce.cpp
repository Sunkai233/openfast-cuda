// adk_iceforce.cpp — IceDyn 冰挤压力(Ice_Split, pressure-area 关系)纯 C++ 逐位复现。
// d=冰相对结构位移; 未接触(d<dxc)→0; 部分穿透(d<R)圆形接触 Cpa·(2h·√(R²-(R-d)²))^(dpa+1)·1e6; 全宽 Cpa·(2Rh)^(dpa+1)·1e6。
// Cpa=挤压强度常数, dpa=压力-面积阶数, h=冰厚, R=结构半径。实数幂用 pow。ReKi=double, -ffp-contract=off。
#include <cmath>
extern "C" double adk_iceforce(double d,double R,double h,double Cpa,double dpa,double dxc){
   if(d < dxc) return 0.0;
   if(d < R)   return Cpa*pow(2*h*pow(R*R-(R-d)*(R-d),0.5),dpa+1)*1.0e6;   // 圆形接触面
   return Cpa*pow(2*R*h,dpa+1)*1.0e6;                                       // 全宽接触
}
