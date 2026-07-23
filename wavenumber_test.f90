! wavenumber_test.f90 — 对照: SeaState 原版 WaveNumber vs C++ adk_wavenumber。
program wavenumber_test
  use iso_c_binding
  implicit none
  integer,parameter :: SiKi=c_float, ReKi=c_double
  interface
    function adk_wavenumber(Omega,g,h) bind(C,name='adk_wavenumber')
      use iso_c_binding
      real(c_float),value :: Omega
      real(c_double),value :: g,h
      real(c_float) :: adk_wavenumber
    end function
  end interface
  real(SiKi) :: Omega, kF, kC, maxd, dloc
  real(ReKi) :: g, h, hs(3)
  integer :: i, hi
  g=9.80665d0; hs=(/200.0d0, 50.0d0, 10.0d0/)   ! 深水 / 中等 / 浅水
  maxd=0.0
  print '(A)', '   h     Omega      k(Fortran)      |F-C|'
  do hi=1,3
    h=hs(hi)
    do i=1,8
      Omega = 0.2*i
      kF = WaveNumber_F(Omega,g,h)
      kC = adk_wavenumber(Omega,g,h)
      dloc = abs(kF-kC)
      maxd = max(maxd, dloc)
      print '(F6.1,F8.2,ES16.6,ES12.2)', h, Omega, kF, dloc
    end do
  end do
  print '(A,ES11.2)', 'SeaState WaveNumber 全局最大逐位差 = ', maxd
  if(maxd==0.0) print '(A)', '*** SeaState WaveNumber (波数色散关系) C++ 逐位复现 bit-identical ***'
contains
  function WaveNumber_F(Omega,g,h) result(k)   ! 复制 SeaState 原版 WaveNumber
    real(SiKi),intent(in)::Omega; real(ReKi),intent(in)::g,h; real(SiKi)::k
    real(SiKi)::A,B,C,C2,CC,E2,X0
    if(Omega==0.0) then; k=0.0; return; end if
    C=Omega*Omega*REAL(h,SiKi)/REAL(g,SiKi); CC=C*C
    if(C<=2.0) then
      X0=SQRT(C)*(1.0+C*(0.169+(0.031*C)))
    else
      E2=EXP(-2.0*C); X0=C*(1.0+(E2*(2.0-(12.0*E2))))
    end if
    if(C<=4.8) then
      C2=CC-X0*X0; A=1.0/(C-C2); B=A*((0.5*LOG((X0+C)/(X0-C)))-X0)
      k=(X0-(B*C2*(1.0+(A*B*C*X0))))/REAL(h,SiKi)
    else
      k=X0/REAL(h,SiKi)
    end if
  end function
end program
