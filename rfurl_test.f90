! rfurl_test.f90 — 对照: ElastoDyn 原版 RFurling 逻辑(Fortran) vs C++ adk_ed_rfurl。
program rfurl_test
  use iso_c_binding
  implicit none
  interface
    function adk_ed_rfurl(RFrlDef,RFrlRate,Spr,USSP,USSpr,DSSP,DSSpr,Dmp,USDP,USDmp,DSDP,DSDmp) bind(C,name='adk_ed_rfurl')
      use iso_c_binding
      real(c_double),value :: RFrlDef,RFrlRate,Spr,USSP,USSpr,DSSP,DSSpr,Dmp,USDP,USDmp,DSDP,DSDmp
      real(c_double) :: adk_ed_rfurl
    end function
  end interface
  real(8) :: D2R, Spr,USSP,USSpr,DSSP,DSSpr,Dmp,USDP,USDmp,DSDP,DSDmp, RFrlDef,RFrlRate, mf,mc,maxd
  real(8) :: rates(2)
  integer :: kd, kr
  D2R = 3.141592653589793d0/180.d0
  Spr=1.0d6; USSP=5.0d0*D2R; USSpr=1.0d7; DSSP=-5.0d0*D2R; DSSpr=1.0d7
  Dmp=1.0d5; USDP=5.0d0*D2R; USDmp=1.0d6; DSDP=-5.0d0*D2R; DSDmp=1.0d6
  rates = (/0.1d0, -0.2d0/)
  maxd = 0.0d0
  print '(A)', '  RFrlDef(deg) RFrlRate    Fortran RFrlMom          C++ RFrlMom         |diff|'
  do kd = -8, 8, 2
    RFrlDef = kd*1.0d0*D2R
    do kr = 1,2
      RFrlRate = rates(kr)
      mf = RFurlF(RFrlDef,RFrlRate)
      mc = adk_ed_rfurl(RFrlDef,RFrlRate,Spr,USSP,USSpr,DSSP,DSSpr,Dmp,USDP,USDmp,DSDP,DSDmp)
      if(abs(mf-mc) > maxd) maxd = abs(mf-mc)
      print '(F9.1,F12.2,2ES24.15,ES11.2)', RFrlDef/D2R, RFrlRate, mf, mc, abs(mf-mc)
    end do
  end do
  print '(A,ES11.2)', 'RFurling 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** ElastoDyn RFurling 转子furl力矩 C++ 逐位复现 bit-identical ***'
contains
  function RFurlF(RFrlDef,RFrlRate) result(RFrlMom)   ! 复制原版 RFrlMod=1
    real(8),intent(in) :: RFrlDef,RFrlRate
    real(8) :: RFrlMom, RFrlSMom, RFrlDMom
    RFrlSMom = -Spr*RFrlDef
    if( RFrlDef > USSP ) then;        RFrlSMom = RFrlSMom - USSpr*( RFrlDef - USSP )
    else if( RFrlDef < DSSP ) then;   RFrlSMom = RFrlSMom - DSSpr*( RFrlDef - DSSP ); end if
    RFrlDMom = -Dmp*RFrlRate
    if( RFrlDef > USDP ) then;        RFrlDMom = RFrlDMom - USDmp*RFrlRate
    else if( RFrlDef < DSDP ) then;   RFrlDMom = RFrlDMom - DSDmp*RFrlRate; end if
    RFrlMom = RFrlSMom + RFrlDMom
  end function
end program
