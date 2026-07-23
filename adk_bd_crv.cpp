// adk_bd_crv.cpp — BeamDyn BD_CrvMatrixR(Wiener-Milenkovic 旋转参数 cc -> 旋转张量 Rr)纯 C++ 逐位复现。
// Rr 按 Fortran 列优先存储: Rr(i,j) = Rr[(j-1)*3 + (i-1)]。几何精确梁(GEBT)处理大旋转的核心。
// bit-identical: 纯算术(乘加+除), 编译 -ffp-contract=off 排除 FMA(运算顺序照搬 Fortran)。
extern "C" void adk_bd_crvmatrixr(const double* cc, double* Rr){
   double c1=cc[0]/4.0, c2=cc[1]/4.0, c3=cc[2]/4.0;
   double c0=0.5*(1.0-c1*c1-c2*c2-c3*c3);
   double tr0=1.0-c0; tr0=2.0/(tr0*tr0);
   Rr[0]=tr0*(c1*c1+c0*c0)-1.0;   // Rr(1,1)
   Rr[1]=tr0*(c1*c2+c0*c3);       // Rr(2,1)
   Rr[2]=tr0*(c1*c3-c0*c2);       // Rr(3,1)
   Rr[3]=tr0*(c1*c2-c0*c3);       // Rr(1,2)
   Rr[4]=tr0*(c2*c2+c0*c0)-1.0;   // Rr(2,2)
   Rr[5]=tr0*(c2*c3+c0*c1);       // Rr(3,2)
   Rr[6]=tr0*(c1*c3+c0*c2);       // Rr(1,3)
   Rr[7]=tr0*(c2*c3-c0*c1);       // Rr(2,3)
   Rr[8]=tr0*(c3*c3+c0*c0)-1.0;   // Rr(3,3)
}
