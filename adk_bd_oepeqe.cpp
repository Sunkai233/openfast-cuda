// adk_bd_oepeqe.cpp — BeamDyn Calc_Oe_Pe_Qe(弹性内力雅可比 Oe/Pe/Qe, 隐式 GA2 求解器)纯 C++ 逐位复现。
// 3×3 列优先 M[i+j*3], 6×6 列优先 M[i+j*6]。SkewSymMat/OuterProduct/MATMUL/TRANSPOSE。-ffp-contract=off 排 FMA。
static void skew(const double* v,double* S){   // NWTC SkewSymMat: S·y = v×y, 列优先
   S[0]=0.0; S[1]=v[2]; S[2]=-v[1]; S[3]=-v[2]; S[4]=0.0; S[5]=v[0]; S[6]=v[1]; S[7]=-v[0]; S[8]=0.0;
}
static void mm3(const double* A,const double* B,double* C){   // C=A·B (3×3 列优先)
   for(int j=0;j<3;j++)for(int i=0;i<3;i++){ double s=0.0; for(int k=0;k<3;k++) s+=A[i+k*3]*B[k+j*3]; C[i+j*3]=s; }
}
extern "C" void adk_bd_calc_oepeqe(const double* RR0,const double* Stif,const double* E1,
   const double* Fc,double cet,double k1s,double* Oe,double* Pe,double* Qe){
   double z[3]={RR0[6],RR0[7],RR0[8]};                     // RR0(:,3) 列3
   double Wrk33[9]; for(int j=0;j<3;j++)for(int i=0;i<3;i++) Wrk33[i+j*3]=z[i]*z[j];   // OuterProduct(z,z)
   double C21[9];   for(int j=0;j<3;j++)for(int i=0;i<3;i++) C21[i+j*3]=Stif[(3+i)+j*6]+cet*k1s*Wrk33[i+j*3]; // Stif(4:6,1:3)+cet·k1s·Wrk33
   double tE[9]; skew(E1,tE);                              // tildeE = SkewSymMat(E1)
   double S11[9]; for(int j=0;j<3;j++)for(int i=0;i<3;i++) S11[i+j*3]=Stif[i+j*6];      // Stif(1:3,1:3)
   double epsi[9]; mm3(S11,tE,epsi);                       // Stif(1:3,1:3)·tildeE
   double mu[9];   mm3(C21,tE,mu);                         // C21·tildeE
   double sFc1[9]; skew(Fc,sFc1);                          // SkewSymMat(Fc(1:3))
   double sFc4[9]; skew(Fc+3,sFc4);                        // SkewSymMat(Fc(4:6))
   for(int i=0;i<36;i++){ Oe[i]=0.0; Pe[i]=0.0; Qe[i]=0.0; }
   // Oe(1:3,4:6)=epsi-skew(Fc1); Oe(4:6,4:6)=mu-skew(Fc4)
   for(int j=0;j<3;j++)for(int i=0;i<3;i++){ Oe[i+(3+j)*6]=epsi[i+j*3]-sFc1[i+j*3]; Oe[(3+i)+(3+j)*6]=mu[i+j*3]-sFc4[i+j*3]; }
   // Pe(4:6,1:3)=transpose(epsi)+skew(Fc1); Pe(4:6,4:6)=transpose(mu)   (transpose: [i+j*3]->[j+i*3])
   for(int j=0;j<3;j++)for(int i=0;i<3;i++){ Pe[(3+i)+j*6]=epsi[j+i*3]+sFc1[i+j*3]; Pe[(3+i)+(3+j)*6]=mu[j+i*3]; }
   // Qe(4:6,4:6)=-matmul(tildeE, Oe(1:3,4:6))
   double OeB[9]; for(int j=0;j<3;j++)for(int i=0;i<3;i++) OeB[i+j*3]=Oe[i+(3+j)*6];
   double tmp[9]; mm3(tE,OeB,tmp);
   for(int j=0;j<3;j++)for(int i=0;i<3;i++) Qe[(3+i)+(3+j)*6]=-tmp[i+j*3];
}
