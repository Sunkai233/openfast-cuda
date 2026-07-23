! bd_mass_test.f90 — 对照: BeamDyn 质量矩阵 Mi + 惯性雅可比 Gi/Ki (Fortran) vs C++。
program bd_mass_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_inertialmass(mmm,RR0mEta,rho,Mi) bind(C,name='adk_bd_inertialmass')
      use iso_c_binding
      real(c_double),value :: mmm
      real(c_double) :: RR0mEta(*),rho(*),Mi(*)
    end subroutine
    subroutine adk_bd_inertialjac(vvv,aaa,RR0mEta,rho,Gi,Ki) bind(C,name='adk_bd_inertialjac')
      use iso_c_binding
      real(c_double) :: vvv(*),aaa(*),RR0mEta(*),rho(*),Gi(*),Ki(*)
    end subroutine
  end interface
  real(8) :: mmm,vvv(6),aaa(6),RR0mEta(3),rho(3,3)
  real(8) :: MiF(6,6),GiF(6,6),KiF(6,6), MiC(36),GiC(36),KiC(36), maxd
  integer :: i,j
  mmm=320.0d0
  vvv=(/0.05d0,-0.03d0,0.01d0, 0.8d0,-0.2d0,0.5d0/)
  aaa=(/0.4d0,0.1d0,-0.2d0, 1.2d0,-0.7d0,0.9d0/)
  RR0mEta=(/2.1d0,-1.3d0,0.7d0/)
  rho=0.0d0; do i=1,3; rho(i,i)=50.0d0*i; end do
  rho(1,2)=8.0d0;rho(2,1)=8.0d0;rho(2,3)=5.0d0;rho(3,2)=5.0d0
  call Mass_F(mmm,RR0mEta,rho, MiF)
  call adk_bd_inertialmass(mmm,RR0mEta,rho, MiC)
  call Jac_F(vvv,aaa,RR0mEta,rho, GiF,KiF)
  call adk_bd_inertialjac(vvv,aaa,RR0mEta,rho, GiC,KiC)
  maxd=0.0d0
  do j=1,6; do i=1,6
    maxd=max(maxd, abs(MiF(i,j)-MiC((j-1)*6+i)), abs(GiF(i,j)-GiC((j-1)*6+i)), abs(KiF(i,j)-KiC((j-1)*6+i)))
  end do; end do
  print '(A,ES11.2)', 'BD 质量矩阵Mi + 惯性雅可比Gi/Ki (各6×6) 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn 质量矩阵+惯性雅可比 (Mi/Gi/Ki) C++ 逐位复现 bit-identical ***'
contains
  subroutine Mass_F(mmm,RR0mEta,rho, Mi)
    real(8),intent(in)::mmm,RR0mEta(3),rho(3,3); real(8),intent(out)::Mi(6,6); integer::i
    Mi=0.0d0; do i=1,3; Mi(i,i)=mmm; end do
    Mi(1:3,4:6)=-SkewSymMat(RR0mEta); Mi(4:6,1:3)=SkewSymMat(RR0mEta); Mi(4:6,4:6)=rho
  end subroutine
  subroutine Jac_F(vvv,aaa,RR0mEta,rho, Gi,Ki)
    real(8),intent(in)::vvv(6),aaa(6),RR0mEta(3),rho(3,3); real(8),intent(out)::Gi(6,6),Ki(6,6)
    real(8)::SSv(3,3),SSm(3,3),epsi(3,3),mu(3,3),nu(3),beta(3),gama(3)
    SSv=SkewSymMat(vvv(4:6)); SSm=SkewSymMat(RR0mEta)
    epsi=matmul(SSv,rho); mu=-matmul(SSv,SSm); nu=matmul(rho,aaa(4:6))
    beta=cross(vvv(4:6),RR0mEta); gama=matmul(rho,vvv(4:6))
    Gi=0.0d0; Gi(1:3,4:6)=-SkewSymMat(beta)+mu; Gi(4:6,4:6)=epsi-SkewSymMat(gama)
    Ki=0.0d0
    Ki(1:3,4:6)=-matmul(SkewSymMat(aaa(4:6)),SSm)+matmul(SSv,mu)
    Ki(4:6,4:6)=matmul(SkewSymMat(aaa(1:3)),SSm)+matmul(rho,SkewSymMat(aaa(4:6)))-SkewSymMat(nu) &
               +matmul(epsi,SSv)-matmul(SSv,SkewSymMat(gama))
  end subroutine
  function SkewSymMat(x) result(S)
    real(8),intent(in)::x(3); real(8)::S(3,3)
    S(1,1)=0;S(1,2)=-x(3);S(1,3)=x(2); S(2,1)=x(3);S(2,2)=0;S(2,3)=-x(1); S(3,1)=-x(2);S(3,2)=x(1);S(3,3)=0
  end function
  function cross(a,b) result(c)
    real(8),intent(in)::a(3),b(3); real(8)::c(3)
    c(1)=a(2)*b(3)-a(3)*b(2);c(2)=a(3)*b(1)-a(1)*b(3);c(3)=a(1)*b(2)-a(2)*b(1)
  end function
end program
