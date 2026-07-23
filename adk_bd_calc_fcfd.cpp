// adk_bd_calc_fcfd.cpp — BeamDyn Calc_Fc_Fd(GEBT 弹性内力核心)纯 C++ 逐位复现。
// 应变 eee=E1-R·E10 / 曲率 kappa → 截面 6×6 刚度 fff=Stif·eee → Dymore 扭转-拉伸耦合 → Fc(截面力) Fd(分布力)。
// 全部矩阵/向量列优先(Fortran): RR0/Stif0/Stif[i+j*N]。复用 adk_bd_crvmatrixr(uuu(4:6)→R)。-ffp-contract=off 排 FMA。
extern "C" void adk_bd_crvmatrixr(const double* cc, double* Rr);   // 复用已逐位复现的旋转单元
extern "C" void adk_bd_calc_fcfd(const double* RR0,const double* uuu,const double* E10,
   const double* E1,const double* kappa,const double* Stif0,const double* Stif,
   double* Fc,double* Fd,double* cet_out,double* k1s_out){
   double R[9];
   adk_bd_crvmatrixr(uuu+3, R);                       // R = BD_CrvMatrixR(uuu(4:6))
   double Rx0p[3];                                    // Rx0p = R·E10  (R 列优先 R[i+j*3])
   for(int i=0;i<3;i++) Rx0p[i]=R[i]*E10[0]+R[i+3]*E10[1]+R[i+6]*E10[2];
   double eee[6];
   eee[0]=E1[0]-Rx0p[0]; eee[1]=E1[1]-Rx0p[1]; eee[2]=E1[2]-Rx0p[2];   // 应变(轴向+剪切)
   eee[3]=kappa[0]; eee[4]=kappa[1]; eee[5]=kappa[2];                   // 曲率
   double fff[6];                                     // fff = Stif·eee  (Stif 列优先 Stif[i+j*6])
   for(int i=0;i<6;i++){ double s=0.0; for(int j=0;j<6;j++) s+=Stif[i+j*6]*eee[j]; fff[i]=s; }
   double e1s = RR0[6]*eee[0]+RR0[7]*eee[1]+RR0[8]*eee[2];   // RR0(:,3)·eee(1:3)
   double k1s = RR0[6]*eee[3]+RR0[7]*eee[4]+RR0[8]*eee[5];   // RR0(:,3)·eee(4:6)
   double cet = Stif0[3+3*6] + Stif0[4+4*6];                 // Stif0(4,4)+Stif0(5,5)
   Fc[0]=fff[0]+0.5*cet*k1s*k1s*RR0[6];   Fc[1]=fff[1]+0.5*cet*k1s*k1s*RR0[7];   Fc[2]=fff[2]+0.5*cet*k1s*k1s*RR0[8];
   Fc[3]=fff[3]+cet*e1s*k1s*RR0[6];       Fc[4]=fff[4]+cet*e1s*k1s*RR0[7];       Fc[5]=fff[5]+cet*e1s*k1s*RR0[8];
   Fd[0]=0.0; Fd[1]=0.0; Fd[2]=0.0;
   Fd[3]=Fc[1]*E1[2]-Fc[2]*E1[1];   Fd[4]=Fc[2]*E1[0]-Fc[0]*E1[2];   Fd[5]=Fc[0]*E1[1]-Fc[1]*E1[0];   // cross(Fc(1:3),E1)
   *cet_out=cet; *k1s_out=k1s;
}
