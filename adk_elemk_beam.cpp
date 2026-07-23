// adk_elemk_beam.cpp — SubDyn ElemK_Beam(Timoshenko 12×12 梁单元刚度 + DirCos 坐标变换)纯 C++ 逐位复现。
// 局部刚度: 轴向 EA/L, 弯曲 12EI/L³, 扭转 GJ/L, 剪切修正 Kx/Ky; 再 K=DC·K·DCᵀ(DC 块对角 DirCos)。
// FEKi=double, 字面量都带 _FEKi(无 single 坑)。K/DirCos 列优先。MATMUL 累加顺序照搬, -ffp-contract=off。
extern "C" void adk_elemk_beam(double A,double L,double Ixx,double Iyy,double Jzz,int Shear,
   double kappa_x,double kappa_y,double E,double G,const double* DirCos,double* K){
   double Ax=kappa_x*A, Ay=kappa_y*A, Kx,Ky;
   for(int i=0;i<144;i++) K[i]=0.0;
   if(Shear){ Kx=12.0*E*Iyy/(G*Ax*L*L); Ky=12.0*E*Ixx/(G*Ay*L*L); } else { Kx=0.0; Ky=0.0; }
   #define KK(i,j) K[((i)-1)+((j)-1)*12]
   KK(9,9)=E*A/L;
   KK(7,7)=12.0*E*Iyy/(L*L*L*(1.0+Kx));   KK(8,8)=12.0*E*Ixx/(L*L*L*(1.0+Ky));
   KK(12,12)=G*Jzz/L;
   KK(10,10)=(4.0+Ky)*E*Ixx/(L*(1.0+Ky)); KK(11,11)=(4.0+Kx)*E*Iyy/(L*(1.0+Kx));
   KK(2,4)=-6.0*E*Ixx/(L*L*(1.0+Ky));      KK(1,5)=6.0*E*Iyy/(L*L*(1.0+Kx));
   KK(4,10)=(2.0-Ky)*E*Ixx/(L*(1.0+Ky));   KK(5,11)=(2.0-Kx)*E*Iyy/(L*(1.0+Kx));
   KK(3,3)=KK(9,9); KK(1,1)=KK(7,7); KK(2,2)=KK(8,8); KK(6,6)=KK(12,12); KK(4,4)=KK(10,10); KK(5,5)=KK(11,11);
   KK(4,2)=KK(2,4); KK(5,1)=KK(1,5); KK(10,4)=KK(4,10); KK(11,5)=KK(5,11);
   KK(12,6)=-KK(6,6); KK(10,2)=KK(4,2); KK(11,1)=KK(5,1); KK(9,3)=-KK(3,3); KK(7,1)=-KK(1,1); KK(8,2)=-KK(2,2);
   KK(6,12)=-KK(6,6); KK(2,10)=KK(4,2); KK(1,11)=KK(5,1); KK(3,9)=-KK(3,3); KK(1,7)=-KK(1,1); KK(2,8)=-KK(2,2);
   KK(11,7)=-KK(5,1); KK(10,8)=-KK(4,2); KK(7,11)=-KK(5,1); KK(8,10)=-KK(4,2);
   KK(7,5)=-KK(5,1); KK(5,7)=-KK(5,1); KK(8,4)=-KK(4,2); KK(4,8)=-KK(4,2);
   #undef KK
   double DC[144]; for(int i=0;i<144;i++) DC[i]=0.0;
   for(int blk=0;blk<4;blk++){ int o=blk*3; for(int c=0;c<3;c++)for(int r=0;r<3;r++) DC[(o+r)+(o+c)*12]=DirCos[r+c*3]; }
   double tmp[144];
   for(int j=0;j<12;j++)for(int i=0;i<12;i++){ double s=0.0; for(int k=0;k<12;k++) s+=DC[i+k*12]*K[k+j*12]; tmp[i+j*12]=s; } // DC·K
   for(int j=0;j<12;j++)for(int i=0;i<12;i++){ double s=0.0; for(int k=0;k<12;k++) s+=tmp[i+k*12]*DC[j+k*12]; K[i+j*12]=s; } // ·DCᵀ
}
