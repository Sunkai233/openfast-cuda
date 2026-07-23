! wd_flux_test.f90 — 对照: WakeDynamics WakeDiam 质量流/动量流累积 Fortran vs C++。
program wd_flux_test
  use iso_c_binding
  implicit none
  integer,parameter :: ReKi=c_double
  real(ReKi),parameter :: pi=3.141592653589793_ReKi
  interface
    subroutine adk_wd_massflux(nr,dr,Vx,r,m) bind(C,name='adk_wd_massflux')
      use iso_c_binding
      integer(c_int),value :: nr
      real(c_double),value :: dr
      real(c_double) :: Vx(*),r(*),m(*)
    end subroutine
    subroutine adk_wd_mtmflux(nr,dr,Vx,r,m) bind(C,name='adk_wd_mtmflux')
      use iso_c_binding
      integer(c_int),value :: nr
      real(c_double),value :: dr
      real(c_double) :: Vx(*),r(*),m(*)
    end subroutine
  end interface
  integer,parameter :: nr=12
  real(ReKi) :: dr,Vx(0:nr-1),r(0:nr-1),mF(0:nr-1),mC(nr),maxd
  integer :: i
  dr=5.0_ReKi
  do i=0,nr-1
    r(i)=dr*i
    Vx(i)=-8.0_ReKi*exp(-((r(i)-0.0_ReKi)/40.0_ReKi)**2)   ! 高斯型轴向速度亏损
  end do
  maxd=0.0_ReKi
  ! 质量流
  call MassFlux_F(nr,dr,Vx,r,mF)
  call adk_wd_massflux(nr,dr,Vx,r,mC)
  do i=0,nr-1; maxd=max(maxd,abs(mF(i)-mC(i+1))); end do
  print '(A,ES14.6)','质量流 m(nr-1) Fortran = ',mF(nr-1)
  ! 动量流
  call MtmFlux_F(nr,dr,Vx,r,mF)
  call adk_wd_mtmflux(nr,dr,Vx,r,mC)
  do i=0,nr-1; maxd=max(maxd,abs(mF(i)-mC(i+1))); end do
  print '(A,ES14.6)','动量流 m(nr-1) Fortran = ',mF(nr-1)
  print '(A,ES11.2)','WakeDynamics 尾流质量流/动量流累积 最大逐位差 = ',maxd
  if(maxd==0.0_ReKi) print '(A)','*** WakeDynamics 尾流质量流/动量流累积积分 C++ 逐位复现 bit-identical ***'
contains
  subroutine MassFlux_F(nr,dr,Vx,r,m)
    integer,intent(in)::nr; real(ReKi),intent(in)::dr,Vx(0:nr-1),r(0:nr-1); real(ReKi),intent(out)::m(0:nr-1)
    integer::i
    m(0)=0.0
    do i=1,nr-1; m(i)=m(i-1)+pi*dr*(Vx(i)*r(i)+Vx(i-1)*r(i-1)); end do
  end subroutine
  subroutine MtmFlux_F(nr,dr,Vx,r,m)
    integer,intent(in)::nr; real(ReKi),intent(in)::dr,Vx(0:nr-1),r(0:nr-1); real(ReKi),intent(out)::m(0:nr-1)
    integer::i
    m(0)=0.0
    do i=1,nr-1; m(i)=m(i-1)+pi*dr*((Vx(i)**2)*r(i)+(Vx(i-1)**2)*r(i-1)); end do
  end subroutine
end program
