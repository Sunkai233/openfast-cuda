// adk_bd_force.cpp — BeamDyn GEBT 惯性力 BD_InertialForce + 重力 BD_GravityForce 纯 C++ 逐位复现。
// rho 为 3×3 列优先 rho[i+j*3]; vvv/aaa 为 6 维(1:3 平动, 4:6 转动); RR0mEta/grav 为 3 维。-ffp-contract=off 排 FMA。
// 惯性力: Fi(1:3)=m·a + α×mEta + ω×(ω×mEta); Fi(4:6)=mEta×a + ρ·α + ω×(ρ·ω)。
extern "C" void adk_bd_inertialforce(double mmm,const double* vvv,const double* aaa,
   const double* RR0mEta,const double* rho,double* Fi){
   const double* om=vvv+3;   // ω = vvv(4:6)
   const double* al=aaa+3;   // α = aaa(4:6)
   double beta[3]={ om[1]*RR0mEta[2]-om[2]*RR0mEta[1], om[2]*RR0mEta[0]-om[0]*RR0mEta[2], om[0]*RR0mEta[1]-om[1]*RR0mEta[0] }; // ω×mEta
   double gama[3],nu[3];
   for(int i=0;i<3;i++){ gama[i]=rho[i]*om[0]+rho[i+3]*om[1]+rho[i+6]*om[2];   // ρ·ω
                         nu[i]  =rho[i]*al[0]+rho[i+3]*al[1]+rho[i+6]*al[2]; } // ρ·α
   double c1[3]={ al[1]*RR0mEta[2]-al[2]*RR0mEta[1], al[2]*RR0mEta[0]-al[0]*RR0mEta[2], al[0]*RR0mEta[1]-al[1]*RR0mEta[0] }; // α×mEta
   double c2[3]={ om[1]*beta[2]-om[2]*beta[1], om[2]*beta[0]-om[0]*beta[2], om[0]*beta[1]-om[1]*beta[0] };                   // ω×beta
   for(int i=0;i<3;i++) Fi[i]=mmm*aaa[i]+c1[i]+c2[i];
   double c3[3]={ RR0mEta[1]*aaa[2]-RR0mEta[2]*aaa[1], RR0mEta[2]*aaa[0]-RR0mEta[0]*aaa[2], RR0mEta[0]*aaa[1]-RR0mEta[1]*aaa[0] }; // mEta×a
   double c4[3]={ om[1]*gama[2]-om[2]*gama[1], om[2]*gama[0]-om[0]*gama[2], om[0]*gama[1]-om[1]*gama[0] };                         // ω×gama
   for(int i=0;i<3;i++) Fi[3+i]=c3[i]+nu[i]+c4[i];
}
extern "C" void adk_bd_gravityforce(double mmm,const double* RR0mEta,const double* grav,double* Fg){
   Fg[0]=mmm*grav[0]; Fg[1]=mmm*grav[1]; Fg[2]=mmm*grav[2];
   Fg[3]=RR0mEta[1]*grav[2]-RR0mEta[2]*grav[1];   // cross(RR0mEta, grav)
   Fg[4]=RR0mEta[2]*grav[0]-RR0mEta[0]*grav[2];
   Fg[5]=RR0mEta[0]*grav[1]-RR0mEta[1]*grav[0];
}
