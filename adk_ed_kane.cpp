// adk_ed_kane.cpp — ElastoDyn FillAugMat 核心(Kane方程 blade DOF 组装)纯 C++ 逐位复现。
// 广义质量 M_il = Σ_J m_J·dot(PV_i,PV_l); 广义力 F_i = Σ_J [dot(PV_i, Faero·DR - m·(g·z2+acc)) + dot(PA_i, Maero·DR)]。
// bit-identical: DOT_PRODUCT 按 a0*b0+a1*b1+a2*b2 顺序, 沿节点 J 累加顺序一致, 编译 -ffp-contract=off 排除 FMA。
static double dot3(const double*a,const double*b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
// PLinVelES/PAngVelEM 布局 [J*NPSBE*3 + I*3 + d]; M 布局 [I*NPSBE+L](下三角); F[NPSBE]
extern "C" void adk_ed_kane_blade(int NB,int NPSBE,
   const double* PLinVelES, const double* PAngVelEM,
   const double* BElmntMass, const double* FSAero, const double* MMAero,
   const double* DRNodes, const double* LinAccESt,
   double Gravity, const double* z2, double* M, double* F){
   for(int i=0;i<NPSBE*NPSBE;i++) M[i]=0.0;
   for(int i=0;i<NPSBE;i++) F[i]=0.0;
   for(int J=0;J<NB;J++){
      const double* PV = PLinVelES + J*NPSBE*3;
      const double* PA = PAngVelEM + J*NPSBE*3;
      // 广义质量(下三角): M(I,L) += m_J·dot(PV_I, PV_L)
      for(int L=0;L<NPSBE;L++)
         for(int I=L;I<NPSBE;I++)
            M[I*NPSBE+L] += BElmntMass[J]*dot3(PV+I*3, PV+L*3);
      // 广义力: TmpVec1 = Faero·DR - m·(g·z2 + acc); TmpVec3 = Maero·DR
      double T1[3], T3[3];
      for(int d=0;d<3;d++){
         T1[d] = FSAero[J*3+d]*DRNodes[J] - BElmntMass[J]*( Gravity*z2[d] + LinAccESt[J*3+d] );
         T3[d] = MMAero[J*3+d]*DRNodes[J];
      }
      for(int I=0;I<NPSBE;I++){          // (F+d1)+d2 顺序匹配 Fortran: Ff = Ff + DOT_PRODUCT(..) + DOT_PRODUCT(..)
         F[I] += dot3(PV+I*3, T1);
         F[I] += dot3(PA+I*3, T3);
      }
   }
}
