// adk_bd_crvcompose.cpp — BeamDyn BD_CrvCompose(Wiener-Milenkovic 旋转参数组合, Bauchau 公式)纯 C++ 逐位复现。
// rr = R1(*) ∘ R2(*); flag 选 R/R^T: 0=R1R2, 1=R1R2T(q取反), 2=R1TR2(p取反), 3=R1TR2T(都取反)。
// bit-identical: dot/cross 顺序照搬, 数组表达式左结合, 编译 -ffp-contract=off 排 FMA。
extern "C" void adk_bd_crvcompose(double* rr,const double* pp,const double* qq,int flag){
   double sp = (flag==2||flag==3) ? -1.0 : 1.0;   // R1^T → p 取反
   double sq = (flag==1||flag==3) ? -1.0 : 1.0;   // R2^T → q 取反
   double p[3],q[3];
   for(int i=0;i<3;i++){ p[i]=sp*pp[i]; q[i]=sq*qq[i]; }
   double pp0 = 2.0 - (p[0]*p[0]+p[1]*p[1]+p[2]*p[2])/8.0;
   double qq0 = 2.0 - (q[0]*q[0]+q[1]*q[1]+q[2]*q[2])/8.0;
   double D1 = (4.0-pp0)*(4.0-qq0);
   double D2 = pp0*qq0 - (p[0]*q[0]+p[1]*q[1]+p[2]*q[2]);
   double tr1 = (D2>=0.0) ? 4.0/(D1+D2) : -4.0/(D1-D2);
   double cx=p[1]*q[2]-p[2]*q[1], cy=p[2]*q[0]-p[0]*q[2], cz=p[0]*q[1]-p[1]*q[0];   // p×q
   rr[0] = tr1*(qq0*p[0]+pp0*q[0]+cx);
   rr[1] = tr1*(qq0*p[1]+pp0*q[1]+cy);
   rr[2] = tr1*(qq0*p[2]+pp0*q[2]+cz);
}
