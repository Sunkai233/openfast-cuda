! bd_force_test.f90 — 对照: BeamDyn 原版 BD_InertialForce/BD_GravityForce 逻辑 vs C++。
program bd_force_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_inertialforce(mmm,vvv,aaa,RR0mEta,rho,Fi) bind(C,name='adk_bd_inertialforce')
      use iso_c_binding
      real(c_double),value :: mmm
      real(c_double) :: vvv(*),aaa(*),RR0mEta(*),rho(*),Fi(*)
    end subroutine
    subroutine adk_bd_gravityforce(mmm,RR0mEta,grav,Fg) bind(C,name='adk_bd_gravityforce')
      use iso_c_binding
      real(c_double),value :: mmm
      real(c_double) :: RR0mEta(*),grav(*),Fg(*)
    end subroutine
  end interface
  real(8) :: mmm, vvv(6),aaa(6),RR0mEta(3),rho(3,3),grav(3)
  real(8) :: FiF(6),FiC(6),FgF(6),FgC(6), maxd
  integer :: i,j
  mmm=320.0d0
  vvv=(/0.05d0,-0.03d0,0.01d0, 0.8d0,-0.2d0,0.5d0/)    ! 速度(平动+角速度)
  aaa=(/0.4d0,0.1d0,-0.2d0, 1.2d0,-0.7d0,0.9d0/)       ! 加速度(平动+角加速度)
  RR0mEta=(/2.1d0,-1.3d0,0.7d0/)                       ! 质量×偏心(旋转后)
  grav=(/0.0d0,0.0d0,-9.80665d0/)
  rho=0.0d0
  do i=1,3; rho(i,i)=50.0d0*i; end do
  rho(1,2)=8.0d0; rho(2,1)=8.0d0; rho(2,3)=5.0d0; rho(3,2)=5.0d0   ! 转动惯量(含惯性积)
  call Inertial_F(mmm,vvv,aaa,RR0mEta,rho, FiF)
  call adk_bd_inertialforce(mmm,vvv,aaa,RR0mEta,rho, FiC)
  call Gravity_F(mmm,RR0mEta,grav, FgF)
  call adk_bd_gravityforce(mmm,RR0mEta,grav, FgC)
  maxd=0.0d0
  do i=1,6; maxd=max(maxd, abs(FiF(i)-FiC(i)), abs(FgF(i)-FgC(i))); end do
  print '(A,6ES12.4)', '  Fi(Fortran)=', FiF
  print '(A,6ES12.4)', '  Fi(C++)    =', FiC
  print '(A,ES11.2)', 'BD 惯性力+重力 (Fi/Fg) 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn BD_InertialForce + BD_GravityForce C++ 逐位复现 bit-identical ***'
contains
  subroutine Inertial_F(mmm,vvv,aaa,RR0mEta,rho, Fi)   ! 复制 BeamDyn 原版(Fi 部分)
    real(8),intent(in)::mmm,vvv(6),aaa(6),RR0mEta(3),rho(3,3)
    real(8),intent(out)::Fi(6)
    real(8)::beta(3),gama(3),nu(3)
    beta = cross(vvv(4:6),RR0mEta)
    gama = matmul(rho,vvv(4:6))
    nu   = matmul(rho,aaa(4:6))
    Fi(1:3) = mmm*aaa(1:3) + cross(aaa(4:6),RR0mEta) + cross(vvv(4:6),beta)
    Fi(4:6) = cross(RR0mEta,aaa(1:3)) + nu + cross(vvv(4:6),gama)
  end subroutine
  subroutine Gravity_F(mmm,RR0mEta,grav, Fg)   ! 复制 BeamDyn 原版
    real(8),intent(in)::mmm,RR0mEta(3),grav(3)
    real(8),intent(out)::Fg(6)
    Fg(1:3)=mmm*grav
    Fg(4:6)=cross(RR0mEta,grav)
  end subroutine
  function cross(a,b) result(c)
    real(8),intent(in)::a(3),b(3); real(8)::c(3)
    c(1)=a(2)*b(3)-a(3)*b(2); c(2)=a(3)*b(1)-a(1)*b(3); c(3)=a(1)*b(2)-a(2)*b(1)
  end function
end program
