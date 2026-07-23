! iceforce_test.f90 — 对照: IceDyn 冰挤压力(Ice_Split) Fortran vs C++。
program iceforce_test
  use iso_c_binding
  implicit none
  integer,parameter :: ReKi=c_double
  interface
    function adk_iceforce(d,R,h,Cpa,dpa,dxc) bind(C,name='adk_iceforce')
      use iso_c_binding
      real(c_double),value :: d,R,h,Cpa,dpa,dxc
      real(c_double) :: adk_iceforce
    end function
  end interface
  real(ReKi) :: d,R,h,Cpa,dpa,dxc,fF,fC,maxd
  integer :: i
  R=3.0_ReKi; h=0.5_ReKi; Cpa=1.1_ReKi; dpa=-0.16_ReKi; dxc=0.05_ReKi
  maxd=0.0_ReKi
  do i=0,6
    d=0.5_ReKi*i   ! 0(未接触), 0.5/1.0/1.5/2.0/2.5(圆形), 3.0(全宽)
    fF=IceForce_F(d,R,h,Cpa,dpa,dxc)
    fC=adk_iceforce(d,R,h,Cpa,dpa,dxc)
    maxd=max(maxd,abs(fF-fC))
    print '(A,F4.1,A,ES14.6,A,ES10.2)','d=',d,' IceForce=',fF,' diff=',abs(fF-fC)
  end do
  print '(A,ES11.2)','IceDyn 冰挤压力 最大逐位差 = ',maxd
  if(maxd==0.0_ReKi) print '(A)','*** IceDyn 冰挤压力(pressure-area) C++ 逐位复现 bit-identical ***'
contains
  function IceForce_F(d,R,h,Cpa,dpa,dxc) result(IceForce)
    real(ReKi),intent(in)::d,R,h,Cpa,dpa,dxc; real(ReKi)::IceForce
    if(d < dxc) then
      IceForce=0
    else
      if(d < R) then
        IceForce=Cpa*(2*h*(R**2-(R-d)**2)**0.5)**(dpa+1)*1.0e6
      else
        IceForce=Cpa*(2*R*h)**(dpa+1)*1.0e6
      end if
    end if
  end function
end program
