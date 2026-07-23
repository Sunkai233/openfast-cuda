! yawfric_test.f90 — 对照: ElastoDyn 原版 YawFriction 逻辑(Fortran) vs C++ adk_ed_yawfric。
program yawfric_test
  use iso_c_binding
  implicit none
  interface
    function adk_ed_yawfric(F1,F2,F3,M1,M2,Mzz,Omg,OmgDot,YawFrctMod, &
        M_CSmax,M_FCSmax,M_MCSmax,M_CD,M_FCD,M_MCD,OmgCut,sig_v,sig_v2) bind(C,name='adk_ed_yawfric')
      use iso_c_binding
      real(c_double),value :: F1,F2,F3,M1,M2,Mzz,Omg,OmgDot
      integer(c_int),value :: YawFrctMod
      real(c_double),value :: M_CSmax,M_FCSmax,M_MCSmax,M_CD,M_FCD,M_MCD,OmgCut,sig_v,sig_v2
      real(c_double) :: adk_ed_yawfric
    end function
  end interface
  real(8) :: F1,F2,F3,M1,M2,Mzz,Omg,OmgDot,mf,mc,maxd
  real(8) :: M_CSmax,M_FCSmax,M_MCSmax,M_CD,M_FCD,M_MCD,OmgCut,sig_v,sig_v2
  real(8) :: omgs(5)
  integer :: ko, kz, kdot
  M_CSmax=1.0d4; M_FCSmax=0.1d0; M_MCSmax=0.05d0; M_CD=8.0d3; M_FCD=0.08d0; M_MCD=0.04d0
  OmgCut=1.0d-3; sig_v=1.0d3; sig_v2=500.0d0
  F1=1.0d4; F2=5.0d3; F3=-2.0d5; M1=3.0d5; M2=2.0d5
  omgs = (/0.0d0, 5.0d-4, -5.0d-4, 1.0d-2, -1.0d-2/)
  maxd = 0.0d0
  print '(A)', '  Omg        OmgDot   Mzz      Fortran YawFriMf         C++ YawFriMf        |diff|'
  do ko = 1,5
    Omg = omgs(ko)
    do kdot = 0,1
      OmgDot = kdot*0.1d0
      do kz = -1,1,2
        Mzz = kz*1.0d5
        mf = YawFricF(F1,F2,F3,M1,M2,Mzz,Omg,OmgDot)
        mc = adk_ed_yawfric(F1,F2,F3,M1,M2,Mzz,Omg,OmgDot,2, &
             M_CSmax,M_FCSmax,M_MCSmax,M_CD,M_FCD,M_MCD,OmgCut,sig_v,sig_v2)
        if(abs(mf-mc) > maxd) maxd = abs(mf-mc)
        print '(ES10.2,F8.2,ES10.1,2ES24.15,ES10.1)', Omg, OmgDot, Mzz, mf, mc, abs(mf-mc)
      end do
    end do
  end do
  print '(A,ES11.2)', 'YawFriction 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** ElastoDyn YawFriction 偏航摩擦 C++ 逐位复现 bit-identical ***'
contains
  function YawFricF(F1,F2,F3,M1,M2,Mzz,Omg,OmgDot) result(YawFriMf)  ! 复制原版 YawFrctMod=2
    real(8),intent(in) :: F1,F2,F3,M1,M2,Mzz,Omg,OmgDot
    real(8) :: YawFriMf, temp,Fs,Mb,Mf_vis
    temp = min(0.0d0, F3); Fs = sqrt(F1**2+F2**2); Mb = sqrt(M1**2+M2**2)
    if( EqRN(Omg,0.0d0) ) then
      if( EqRN(OmgDot,0.0d0) ) then
        YawFriMf = -min( M_CSmax*abs(temp)+M_FCSmax*Fs+M_MCSmax*Mb, abs(Mzz) )*sign(1.0d0,Mzz)
      else
        YawFriMf = -min( M_CD*abs(temp)+M_FCD*Fs+M_MCD*Mb, abs(Mzz) )*sign(1.0d0,Mzz)
      end if
    else
      if( abs(Omg) > OmgCut ) then
        Mf_vis = -sig_v*Omg - sig_v2*Omg*abs(Omg)
      else
        Mf_vis = -( sig_v + sig_v2*OmgCut )*Omg
      end if
      YawFriMf = ( M_CD*temp - M_FCD*Fs - M_MCD*Mb )*sign(1.0d0,Omg) + Mf_vis
    end if
  end function
  logical function EqRN(a,b)
    real(8),intent(in) :: a,b
    real(8) :: Tol,frac
    Tol = 50.0d0*epsilon(1.0d0); frac = max(abs(a+b),1.0d0)
    EqRN = abs(a-b) <= frac*Tol
  end function
end program
