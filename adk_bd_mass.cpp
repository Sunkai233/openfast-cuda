// adk_bd_mass.cpp — BeamDyn 质量矩阵 Mi + 惯性雅可比 Gi/Ki(隐式 GA2 积分)纯 C++ 逐位复现。
// 全部 6×6/3×3 列优先 M[i+j*N]。skew/mm3 同前。-ffp-contract=off 排 FMA, 累加左结合照搬。
static void skew(const double* v,double* S){ S[0]=0;S[1]=v[2];S[2]=-v[1];S[3]=-v[2];S[4]=0;S[5]=v[0];S[6]=v[1];S[7]=-v[0];S[8]=0; }
static void mm3(const double* A,const double* B,double* C){ for(int j=0;j<3;j++)for(int i=0;i<3;i++){double s=0;for(int k=0;k<3;k++)s+=A[i+k*3]*B[k+j*3];C[i+j*3]=s;} }
// 质量矩阵 Mi(6×6): [[m·I, -skew(mEta)],[skew(mEta), rho]]
extern "C" void adk_bd_inertialmass(double mmm,const double* RR0mEta,const double* rho,double* Mi){
   for(int i=0;i<36;i++)Mi[i]=0.0;
   for(int i=0;i<3;i++) Mi[i+i*6]=mmm;
   double sm[9]; skew(RR0mEta,sm);
   for(int j=0;j<3;j++)for(int i=0;i<3;i++){ Mi[i+(3+j)*6]=-sm[i+j*3]; Mi[(3+i)+j*6]=sm[i+j*3]; Mi[(3+i)+(3+j)*6]=rho[i+j*3]; }
}
// 惯性雅可比 Gi/Ki(6×6)
extern "C" void adk_bd_inertialjac(const double* vvv,const double* aaa,const double* RR0mEta,const double* rho,double* Gi,double* Ki){
   const double* om=vvv+3; const double* al=aaa+3;
   double SSv[9]; skew(om,SSv);
   double SSm[9]; skew(RR0mEta,SSm);
   double epsi[9]; mm3(SSv,rho,epsi);                     // matmul(SSv,rho)
   double mu[9];   mm3(SSv,SSm,mu); for(int i=0;i<9;i++)mu[i]=-mu[i];   // -matmul(SSv,SSm)
   double nu[3];   for(int i=0;i<3;i++) nu[i]=rho[i]*al[0]+rho[i+3]*al[1]+rho[i+6]*al[2];   // rho·α
   double beta[3]={ om[1]*RR0mEta[2]-om[2]*RR0mEta[1], om[2]*RR0mEta[0]-om[0]*RR0mEta[2], om[0]*RR0mEta[1]-om[1]*RR0mEta[0] };
   double gama[3]; for(int i=0;i<3;i++) gama[i]=rho[i]*om[0]+rho[i+3]*om[1]+rho[i+6]*om[2];  // rho·ω
   double sbeta[9]; skew(beta,sbeta); double sgama[9]; skew(gama,sgama);
   for(int i=0;i<36;i++){ Gi[i]=0.0; Ki[i]=0.0; }
   for(int j=0;j<3;j++)for(int i=0;i<3;i++){ Gi[i+(3+j)*6]=-sbeta[i+j*3]+mu[i+j*3]; Gi[(3+i)+(3+j)*6]=epsi[i+j*3]-sgama[i+j*3]; }
   double sal4[9]; skew(al,sal4);  double sal1[9]; skew(aaa,sal1);  double snu[9]; skew(nu,snu);
   double t1[9],t2[9]; mm3(sal4,SSm,t1); mm3(SSv,mu,t2);   // Ki(1:3,4:6)=-matmul(skew(α),SSm)+matmul(SSv,mu)
   for(int j=0;j<3;j++)for(int i=0;i<3;i++) Ki[i+(3+j)*6]=-t1[i+j*3]+t2[i+j*3];
   double k1[9],k2[9],k4[9],k5[9]; mm3(sal1,SSm,k1); mm3(rho,sal4,k2); mm3(epsi,SSv,k4); mm3(SSv,sgama,k5);
   for(int j=0;j<3;j++)for(int i=0;i<3;i++) Ki[(3+i)+(3+j)*6]=k1[i+j*3]+k2[i+j*3]-snu[i+j*3]+k4[i+j*3]-k5[i+j*3];
}
