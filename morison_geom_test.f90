! morison_geom_test.f90 — 对照: HydroDyn Morison 锥台几何/惯性 Fortran vs C++(三分支)。
program morison_geom_test
  use iso_c_binding
  implicit none
  integer,parameter :: ReKi=c_double
  real(ReKi),parameter :: pi=3.141592653589793_ReKi
  interface
    subroutine adk_cyltaper(R1,R2,H,taperV,h_c) bind(C,name='adk_cyltaper')
      use iso_c_binding; real(c_double),value::R1,R2,H; real(c_double)::taperV,h_c
    end subroutine
    subroutine adk_cylinertia(R1,R2,H,rho,Il,Ir) bind(C,name='adk_cylinertia')
      use iso_c_binding; real(c_double),value::R1,R2,H,rho; real(c_double)::Il,Ir
    end subroutine
    function adk_getalphacyl(R1,R2) bind(C,name='adk_getalphacyl')
      use iso_c_binding; real(c_double),value::R1,R2; real(c_double)::adk_getalphacyl
    end function
  end interface
  real(ReKi) :: R1,R2,H,rho,tvF,hcF,IlF,IrF,aF, tvC,hcC,IlC,IrC,aC, maxd
  integer :: cs
  maxd=0.0d0; rho=7850.0d0; H=10.0d0
  do cs=1,3
    if(cs==1) then; R1=2.0d0; R2=2.0d0
    elseif(cs==2) then; R1=0.0d0; R2=3.0d0
    else; R1=1.5d0; R2=3.0d0; end if
    call Taper_F(R1,R2,H,tvF,hcF);    call adk_cyltaper(R1,R2,H,tvC,hcC)
    call Inertia_F(R1,R2,H,rho,IlF,IrF); call adk_cylinertia(R1,R2,H,rho,IlC,IrC)
    aF=Alpha_F(R1,R2); aC=adk_getalphacyl(R1,R2)
    maxd=max(maxd,abs(tvF-tvC),abs(hcF-hcC),abs(IlF-IlC),abs(IrF-IrC),abs(aF-aC))
    print '(A,I1,A,ES14.6,A,ES14.6,A,ES10.2)','case',cs,' taperV=',tvF,' Ir=',IrF,' d=',max(abs(tvF-tvC),abs(IrF-IrC))
  end do
  print '(A,ES11.2)','Morison锥台几何(V/h_c/Il/Ir/alpha) 最大逐位差=',maxd
  if(maxd==0.0d0) print '(A)','*** HydroDyn Morison 锥台几何+惯性 C++ 逐位复现 bit-identical ***'
contains
  logical function EqualRealNos(a,b)
    real(ReKi),intent(in)::a,b; real(ReKi)::tol
    tol=max(abs(a+b),1.0_ReKi)*(50.0_ReKi*epsilon(1.0_ReKi))
    EqualRealNos=abs(a-b)<=tol
  end function
  subroutine Taper_F(R1,R2,H,taperV,h_c)
    real(ReKi),intent(in)::R1,R2,H; real(ReKi),intent(out)::taperV,h_c; real(ReKi)::m
    m=(R2-R1)/H
    if(EqualRealNos(R1,R2)) then; taperV=abs(pi*R1*R1*H); h_c=H/2.0
    elseif(EqualRealNos(R1,0.0_ReKi)) then; taperV=abs(1.0/3.0*pi*R2*R2*H); h_c=3.0/4.0*H
    else; taperV=abs(pi/3.0/m*(R2**3-R1**3)); h_c=H*(R1**2+2*R1*R2+3*R2**2)/4.0/(R1**2+R1*R2+R2**2); end if
  end subroutine
  subroutine Inertia_F(R1,R2,H,rho,Il,Ir)
    real(ReKi),intent(in)::R1,R2,H,rho; real(ReKi),intent(out)::Il,Ir; real(ReKi)::m,Ir_tip,h_c
    m=(R2-R1)/H
    if(EqualRealNos(R1,R2)) then
      Ir=abs(1.0/12.0*rho*pi*R1*R1*H*(3.0*R1*R1+4.0*H*H)); Il=abs(0.5*rho*pi*R1*R1*H*R1*R1)
    elseif(EqualRealNos(R1,0.0_ReKi)) then
      Ir=abs(rho*pi*(1.0/20.0/m+1.0/5.0/m**3)*R2**5); Il=abs(1.0/10.0*rho*pi/m*R2**5)
    else
      h_c=H*(R1**2+2*R1*R2+3*R2**2)/4.0/(R1**2+R1*R2+R2**2)
      Ir_tip=abs(pi/20.0*rho/m*(1.0+4.0/m**2)*(R2**5-R1**5))
      Ir=abs(Ir_tip-rho/3.0/m*pi*(R2**3-R1**3)*(R1/m+2.0*h_c)*R1/m)
      Il=abs(1.0/10.0/m*rho*pi*(R2**5-R1**5))
    end if
  end subroutine
  function Alpha_F(R1,R2) result(a)
    real(ReKi),intent(in)::R1,R2; real(ReKi)::a
    if(EqualRealNos(R1,R2)) then; a=0.5
    else; a=(R1*R1+2.0*R1*R2+3.0*R2*R2)/4.0/(R1*R1+R1*R2+R2*R2); end if
  end function
end program
