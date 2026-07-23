! seastate_test.f90 — 对照: SeaState JONSWAP + 3双曲传递函数 (Fortran) vs C++。
program seastate_test
  use iso_c_binding
  implicit none
  integer,parameter :: SiKi=c_float, R8Ki=c_double, ReKi=c_double
  interface
    function adk_jonswap(Om,Hs,Tp,Ga) bind(C,name='adk_jonswap')
      use iso_c_binding
      real(c_float),value :: Om,Hs,Tp,Ga
      real(c_float) :: adk_jonswap
    end function
    function adk_coshcosh(k,h,z) bind(C,name='adk_coshcosh')
      use iso_c_binding
      real(c_float),value :: k,z
      real(c_double),value :: h
      real(c_float) :: adk_coshcosh
    end function
    function adk_coshsinh(k,h,z) bind(C,name='adk_coshsinh')
      use iso_c_binding
      real(c_float),value :: k,z
      real(c_double),value :: h
      real(c_float) :: adk_coshsinh
    end function
    function adk_sinhsinh(k,h,z) bind(C,name='adk_sinhsinh')
      use iso_c_binding
      real(c_float),value :: k,z
      real(c_double),value :: h
      real(c_float) :: adk_sinhsinh
    end function
  end interface
  real(SiKi) :: Om,k,z,jF,jC,maxj,maxh,d
  real(ReKi) :: h
  integer :: i,hi
  real(ReKi) :: hs_arr(2)
  ! JONSWAP: Hs=6, Tp=10, Gamma=3.3
  maxj=0.0
  do i=1,10
    Om=0.2*i
    jF=JONSWAP_F(Om,6.0_SiKi,10.0_SiKi,3.3_SiKi)
    jC=adk_jonswap(Om,6.0_SiKi,10.0_SiKi,3.3_SiKi)
    maxj=max(maxj,abs(jF-jC))
  end do
  print '(A,ES11.2)', 'JONSWAP 波谱 最大逐位差 = ', maxj
  ! 双曲传递函数: k 多值, h=深200/浅10, z=-h/2
  maxh=0.0; hs_arr=(/200.0d0,10.0d0/)
  do hi=1,2
    h=hs_arr(hi)
    do i=1,8
      k=0.02*i; z=-real(h,SiKi)*0.3
      d=abs(CCH_F(k,h,z)-adk_coshcosh(k,h,z)); maxh=max(maxh,d)
      d=abs(CSH_F(k,h,z)-adk_coshsinh(k,h,z)); maxh=max(maxh,d)
      d=abs(SSH_F(k,h,z)-adk_sinhsinh(k,h,z)); maxh=max(maxh,d)
    end do
  end do
  print '(A,ES11.2)', '双曲波运动学传递函数(CCH/CSH/SSH) 最大逐位差 = ', maxh
  if(maxj==0.0 .and. maxh==0.0) print '(A)', '*** SeaState JONSWAP + hyperbolic transfer funcs bit-identical ***'
contains
  function JONSWAP_F(Omega,Hs,Tp,Gamma) result(S)
    real(SiKi),intent(in)::Omega,Hs,Tp,Gamma; real(SiKi)::S
    real(SiKi)::Alpha,C,f,fp,fpOvrf4,Sigma
    real(SiKi)::Inv2Pi=0.15915494
    f=Inv2Pi*Omega; fp=1/Tp; fpOvrf4=(fp/f)**4
    C=1.0-(0.287*LOG(GAMMA))
    if(f<=fp) then; Sigma=0.07; else; Sigma=0.09; end if
    Alpha=EXP((-0.5*(((f*Tp)-1.0)/Sigma)**2))
    S=Inv2Pi*C*(0.3125*Hs*Hs*fpOvrf4/f)*EXP((-1.25*fpOvrf4))*(GAMMA**Alpha)
  end function
  function CCH_F(k,h,z) result(r)
    real(SiKi),intent(in)::k,z; real(ReKi),intent(in)::h; real(SiKi)::r
    if(k*h>89.4_SiKi) then; r=EXP(k*z)+EXP(-k*(z+2.0_SiKi*REAL(h,SiKi)))
    else; r=REAL(COSH(k*(z+REAL(h,SiKi))),R8Ki)/COSH(k*REAL(h,SiKi)); end if
  end function
  function CSH_F(k,h,z) result(r)
    real(SiKi),intent(in)::k,z; real(ReKi),intent(in)::h; real(SiKi)::r
    if(k<EPSILON(0.0_SiKi)) then; r=HUGE(k)
    elseif(k*REAL(h,SiKi)>89.4_SiKi) then; r=EXP(k*z)+EXP(-k*(z+2.0_SiKi*REAL(h,SiKi)))
    else; r=COSH(k*(z+REAL(h,SiKi)))/SINH(k*REAL(h,SiKi)); end if
  end function
  function SSH_F(k,h,z) result(r)
    real(SiKi),intent(in)::k,z; real(ReKi),intent(in)::h; real(SiKi)::r
    if(k==0.0_SiKi) then; r=1.0
    elseif(k*REAL(h,SiKi)>89.4_SiKi) then; r=EXP(k*z)-EXP(-k*(z+2.0_SiKi*h))
    else; r=SINH(k*(z+REAL(h,SiKi)))/SINH(k*REAL(h,SiKi)); end if
  end function
end program
