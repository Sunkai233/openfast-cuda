! elemk_test.f90 — 对照: SubDyn ElemK_Beam(Timoshenko 12×12 梁刚度) Fortran vs C++。
program elemk_test
  use iso_c_binding
  implicit none
  integer,parameter :: ReKi=c_double, FEKi=c_double
  interface
    subroutine adk_elemk_beam(A,L,Ixx,Iyy,Jzz,Shear,kx,ky,E,G,DirCos,K) bind(C,name='adk_elemk_beam')
      use iso_c_binding
      real(c_double),value :: A,L,Ixx,Iyy,Jzz,kx,ky,E,G
      integer(c_int),value :: Shear
      real(c_double) :: DirCos(*),K(*)
    end subroutine
  end interface
  real(ReKi) :: A,L,Ixx,Iyy,Jzz,kx,ky,E,G
  real(FEKi) :: DirCos(3,3),KF(12,12),KC(144),maxd,th,ca,sa
  integer :: i,j
  A=0.05_ReKi; L=8.0_ReKi; Ixx=2.0e-4_ReKi; Iyy=2.0e-4_ReKi; Jzz=4.0e-4_ReKi
  kx=0.53_ReKi; ky=0.53_ReKi; E=2.1e11_ReKi; G=8.0e10_ReKi
  th=0.4_FEKi; ca=cos(th); sa=sin(th)   ! 绕 z 旋转的 DirCos(任意方向梁)
  DirCos=reshape((/ ca,sa,0.0_FEKi, -sa,ca,0.0_FEKi, 0.0_FEKi,0.0_FEKi,1.0_FEKi /),(/3,3/))
  call ElemK_F(A,L,Ixx,Iyy,Jzz,.true.,kx,ky,E,G,DirCos,KF)
  call adk_elemk_beam(A,L,Ixx,Iyy,Jzz,1,kx,ky,E,G,DirCos,KC)
  maxd=0.0_FEKi
  do j=1,12; do i=1,12; maxd=max(maxd,abs(KF(i,j)-KC((j-1)*12+i))); end do; end do
  print '(A,ES13.5)', 'K(9,9)=EA/L Fortran = ', KF(9,9)
  print '(A,ES13.5)', 'K(1,1) (弯曲)       = ', KF(1,1)
  print '(A,ES11.2)', 'SubDyn ElemK_Beam(12×12=144元素) 最大逐位差 = ', maxd
  if(maxd==0.0_FEKi) print '(A)', '*** SubDyn ElemK_Beam(Timoshenko梁单元刚度) C++ 逐位复现 bit-identical ***'
contains
  subroutine ElemK_F(A,L,Ixx,Iyy,Jzz,Shear,kappa_x,kappa_y,E,G,DirCos,K)
    real(ReKi),intent(in)::A,L,Ixx,Iyy,Jzz,E,G,kappa_x,kappa_y
    real(FEKi),intent(in)::DirCos(3,3); logical,intent(in)::Shear
    real(FEKi),intent(out)::K(12,12)
    real(FEKi)::Ax,Ay,Kx,Ky,DC(12,12)
    Ax=kappa_x*A; Ay=kappa_y*A; K(1:12,1:12)=0.0_FEKi
    if(Shear) then; Kx=12.0_FEKi*E*Iyy/(G*Ax*L*L); Ky=12.0_FEKi*E*Ixx/(G*Ay*L*L)
    else; Kx=0.0_FEKi; Ky=0.0_FEKi; end if
    K(9,9)=E*A/L
    K(7,7)=12.0_FEKi*E*Iyy/(L*L*L*(1.0_FEKi+Kx)); K(8,8)=12.0_FEKi*E*Ixx/(L*L*L*(1.0_FEKi+Ky))
    K(12,12)=G*Jzz/L
    K(10,10)=(4.0_FEKi+Ky)*E*Ixx/(L*(1.0_FEKi+Ky)); K(11,11)=(4.0_FEKi+Kx)*E*Iyy/(L*(1.0_FEKi+Kx))
    K(2,4)=-6._FEKi*E*Ixx/(L*L*(1.0_FEKi+Ky)); K(1,5)=6._FEKi*E*Iyy/(L*L*(1.0_FEKi+Kx))
    K(4,10)=(2.0_FEKi-Ky)*E*Ixx/(L*(1.0_FEKi+Ky)); K(5,11)=(2.0_FEKi-Kx)*E*Iyy/(L*(1.0_FEKi+Kx))
    K(3,3)=K(9,9); K(1,1)=K(7,7); K(2,2)=K(8,8); K(6,6)=K(12,12); K(4,4)=K(10,10); K(5,5)=K(11,11)
    K(4,2)=K(2,4); K(5,1)=K(1,5); K(10,4)=K(4,10); K(11,5)=K(5,11)
    K(12,6)=-K(6,6); K(10,2)=K(4,2); K(11,1)=K(5,1); K(9,3)=-K(3,3); K(7,1)=-K(1,1); K(8,2)=-K(2,2)
    K(6,12)=-K(6,6); K(2,10)=K(4,2); K(1,11)=K(5,1); K(3,9)=-K(3,3); K(1,7)=-K(1,1); K(2,8)=-K(2,2)
    K(11,7)=-K(5,1); K(10,8)=-K(4,2); K(7,11)=-K(5,1); K(8,10)=-K(4,2)
    K(7,5)=-K(5,1); K(5,7)=-K(5,1); K(8,4)=-K(4,2); K(4,8)=-K(4,2)
    DC=0.0_FEKi; DC(1:3,1:3)=DirCos; DC(4:6,4:6)=DirCos; DC(7:9,7:9)=DirCos; DC(10:12,10:12)=DirCos
    K=matmul(matmul(DC,K),transpose(DC))
  end subroutine
end program
