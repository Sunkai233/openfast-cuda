// adk_wavenumber.cpp — SeaState WaveNumber(波数色散关系 k·tanh(kh)=ω²/g)纯 C++ 逐位复现。
// Newman 高阶初值 + 一次二次牛顿迭代(7 位精度)。注意: OpenFAST 此函数用 SiKi(单精度 float) 计算!
// Omega/中间量/返回值全 float; g,h 输入 double 但立即转 float(REAL(h,SiKi))。-ffp-contract=off。
#include <cmath>
extern "C" float adk_wavenumber(float Omega, double g, double h){
   if(Omega==0.0f) return 0.0f;
   float C  = Omega*Omega*(float)h/(float)g;        // C = ω²·h/g  (左结合, 全 float)
   float CC = C*C;
   float X0;
   if(C<=2.0f){
      X0 = sqrtf(C)*(1.0f + C*(0.169f + (0.031f*C)));
   }else{
      float E2 = expf(-2.0f*C);
      X0 = C*(1.0f + (E2*(2.0f - (12.0f*E2))));
   }
   float k;
   if(C<=4.8f){
      float C2 = CC - X0*X0;
      float A  = 1.0f/(C - C2);
      float B  = A*((0.5f*logf((X0+C)/(X0-C))) - X0);
      k = (X0 - (B*C2*(1.0f + (A*B*C*X0))))/(float)h;
   }else{
      k = X0/(float)h;
   }
   return k;
}
