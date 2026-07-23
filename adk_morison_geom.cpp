// adk_morison_geom.cpp — HydroDyn Morison 锥台几何: CylTaperCalc / CylInertia / GetAlphaCyl 纯 C++ 逐位复现。
// 浮体水动力几何基础(锥台体积→浮力, 惯性矩→质量/附加质量矩阵)。
// ★精度修正(2026-06-26, agent 端到端发现): 真实 OpenFAST build 带 -fdefault-real-8, Fortran 无后缀字面量(1.0/12.0)
//   实际是 DOUBLE, 故用纯 double 字面量(不是 standalone 无 flag 时的 single)。整数幂用重复乘匹配 gfortran 内联。
#include <cmath>
#include <cfloat>
static bool eqreal(double a,double b){ double t=fmax(fabs(a+b),1.0)*(50.0*DBL_EPSILON); return fabs(a-b)<=t; }
static inline double p3(double x){ return x*x*x; }            // x**3 重复乘
static inline double p5(double x){ return x*x*x*x*x; }        // x**5 重复乘
static const double PI=3.141592653589793;
extern "C" void adk_cyltaper(double R1,double R2,double H,double* taperV,double* h_c){
   double m=(R2-R1)/H;
   if(eqreal(R1,R2)){ *taperV=fabs(PI*R1*R1*H); *h_c=H/2.0; }
   else if(eqreal(R1,0.0)){ *taperV=fabs(1.0/3.0*PI*R2*R2*H); *h_c=3.0/4.0*H; }
   else{ *taperV=fabs(PI/3.0/m*(p3(R2)-p3(R1)));
         *h_c=H*(R1*R1+2*R1*R2+3*R2*R2)/4.0/(R1*R1+R1*R2+R2*R2); }
}
extern "C" void adk_cylinertia(double R1,double R2,double H,double rho,double* Il,double* Ir){
   double m=(R2-R1)/H, h_c;
   if(eqreal(R1,R2)){ *Ir=fabs(1.0/12.0*rho*PI*R1*R1*H*(3.0*R1*R1+4.0*H*H)); *Il=fabs(0.5*rho*PI*R1*R1*H*R1*R1); }
   else if(eqreal(R1,0.0)){ *Ir=fabs(rho*PI*(1.0/20.0/m+1.0/5.0/p3(m))*p5(R2)); *Il=fabs(1.0/10.0*rho*PI/m*p5(R2)); }
   else{ h_c=H*(R1*R1+2*R1*R2+3*R2*R2)/4.0/(R1*R1+R1*R2+R2*R2);
         double Ir_tip=fabs(PI/20.0*rho/m*(1.0+4.0/(m*m))*(p5(R2)-p5(R1)));
         *Ir=fabs(Ir_tip - rho/3.0/m*PI*(p3(R2)-p3(R1))*(R1/m+2.0*h_c)*R1/m);
         *Il=fabs(1.0/10.0/m*rho*PI*(p5(R2)-p5(R1))); }
}
extern "C" double adk_getalphacyl(double R1,double R2){
   if(eqreal(R1,R2)) return 0.5;
   return (R1*R1+2.0*R1*R2+3.0*R2*R2)/4.0/(R1*R1+R1*R2+R2*R2);
}
