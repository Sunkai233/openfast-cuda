// adk_uniform_getvel.cpp — InflowWind UniformField_GetVel(均匀风速)纯 C++ 逐位复现。
// V1 = VelH·((z/RefHt)^ShrV + (ShrH·水平剪切 + LinShrV·垂直剪切)/RefLength) + VelGust; 再上升流角+风向旋转。
// ShrV 实数幂律指数(用 pow)。Position 1-based: (1)=x,(2)=y,(3)=z -> [0],[1],[2]。ReKi=double, -ffp-contract=off。
#include <cmath>
extern "C" void adk_uniform_getvel(double RefHeight,double RefLength,
   double VelH,double ShrV,double ShrH,double LinShrV,double VelGust,double VelV,
   double CosAngleV,double SinAngleV,double CosAngleH,double SinAngleH,
   const double* Position, double* Velocity){
   double V1 = VelH*(pow(Position[2]/RefHeight, ShrV)
                    + (ShrH*(Position[1]*CosAngleH + Position[0]*SinAngleH)
                       + LinShrV*(Position[2]-RefHeight))/RefLength)
             + VelGust;
   double V1_rotate = CosAngleV*V1 - SinAngleV*VelV;
   double VZ_rotate = SinAngleV*V1 + CosAngleV*VelV;
   Velocity[0] =  V1_rotate*CosAngleH;
   Velocity[1] = -V1_rotate*SinAngleH;
   Velocity[2] =  VZ_rotate;
}
