! teeter_test.f90 — 对照: ElastoDyn 原版 Teeter 逻辑(Fortran) vs C++ adk_ed_teeter,逐位对比。
program teeter_test
  use iso_c_binding
  implicit none
  interface
    function adk_ed_teeter(TeetDef,TeetRate,SStP,SSSp,HStP,HSSp,DmpP,Dmp,CDmp) bind(C,name='adk_ed_teeter')
      use iso_c_binding
      real(c_double),value :: TeetDef,TeetRate,SStP,SSSp,HStP,HSSp,DmpP,Dmp,CDmp
      real(c_double) :: adk_ed_teeter
    end function
  end interface
  real(8) :: D2R, SStP,SSSp,HStP,HSSp,DmpP,Dmp,CDmp, TeetDef,TeetRate, mf,mc,maxd
  real(8) :: rates(3)
  integer :: kd, kr
  D2R = 3.141592653589793d0/180.d0
  SStP=1.0d0*D2R; SSSp=1.0d6; HStP=3.0d0*D2R; HSSp=1.0d7; DmpP=0.0d0; Dmp=1.0d5; CDmp=1.0d4
  rates = (/0.0d0, 0.1d0, -0.2d0/)
  maxd = 0.0d0
  print '(A)', '  TeetDef(deg) TeetRate     Fortran TeetMom          C++ TeetMom         |diff|'
  do kd = -4, 4
    TeetDef = kd*1.0d0*D2R
    do kr = 1,3
      TeetRate = rates(kr)
      mf = TeeterF(TeetDef,TeetRate)
      mc = adk_ed_teeter(TeetDef,TeetRate,SStP,SSSp,HStP,HSSp,DmpP,Dmp,CDmp)
      if(abs(mf-mc) > maxd) maxd = abs(mf-mc)
      print '(F9.1,F12.2,2ES24.15,ES11.2)', TeetDef/D2R, TeetRate, mf, mc, abs(mf-mc)
    end do
  end do
  print '(A,ES11.2)', 'Teeter 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** ElastoDyn Teeter 跷跷板力矩 C++ 逐位复现 bit-identical ***'
contains
  function TeeterF(TeetDef,TeetRate) result(TeetMom)   ! 复制 ElastoDyn 原版 Teeter(TeetMod=1)
    real(8),intent(in) :: TeetDef,TeetRate
    real(8) :: TeetMom, AbsDef,SprgDef,StopDef,TeetKMom,TeetSMom,TeetDMom,TeetFMom
    AbsDef = abs(TeetDef)
    SprgDef = AbsDef - SStP
    if(SprgDef > 0.0d0) then; TeetKMom = -sign(SprgDef*SSSp, TeetDef); else; TeetKMom = 0.0d0; end if
    StopDef = AbsDef - HStP
    if(StopDef > 0.0d0) then; TeetSMom = -HSSp*sign(StopDef, TeetDef); else; TeetSMom = 0.0d0; end if
    if(abs(TeetDef) > DmpP) then; TeetDMom = -Dmp*TeetRate; else; TeetDMom = 0.0d0; end if
    if(.not. EqRN(TeetRate,0.0d0)) then; TeetFMom = 0.0d0; else; TeetFMom = -sign(CDmp, TeetRate); end if
    TeetMom = TeetSMom + TeetDMom + TeetKMom + TeetFMom
  end function
  logical function EqRN(a,b)   ! NWTC EqualRealNos(50·eps)
    real(8),intent(in) :: a,b
    real(8) :: Tol,frac
    Tol = 50.0d0*epsilon(1.0d0); frac = max(abs(a+b),1.0d0)
    EqRN = abs(a-b) <= frac*Tol
  end function
end program
