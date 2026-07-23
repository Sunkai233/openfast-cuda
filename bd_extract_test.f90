! bd_extract_test.f90 — 对照: BeamDyn 原版 BD_CrvExtractCrv vs C++(往返: CrvMatrixR 生成 R -> ExtractCrv)。
program bd_extract_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_crvextractcrv(R,cc) bind(C,name='adk_bd_crvextractcrv')
      use iso_c_binding
      real(c_double) :: R(*),cc(*)
    end subroutine
  end interface
  real(8) :: cc0(3),R(3,3),ccF(3),ccC(3),maxd,dloc, rt
  integer :: k
  maxd=0.0d0
  print '(A)', '  case   cc0(1..3)                  extract|F-C|'
  do k=1,5
    cc0=(/0.21d0*k,-0.12d0*k,0.17d0*k/)
    call BD_CrvMatrixR(cc0,R)            ! 生成旋转矩阵
    call ExtractCrv_F(R,ccF)
    call adk_bd_crvextractcrv(R,ccC)
    dloc=max(abs(ccF(1)-ccC(1)),abs(ccF(2)-ccC(2)),abs(ccF(3)-ccC(3)))
    rt=max(abs(ccF(1)-cc0(1)),abs(ccF(2)-cc0(2)),abs(ccF(3)-cc0(3)))   ! 往返误差(应≈0)
    maxd=max(maxd,dloc)
    print '(I5,3F9.4,ES16.2)', k, cc0, dloc
  end do
  print '(A,ES11.2)', 'BD_CrvExtractCrv (旋转矩阵->Wiener-Milenkovic参数) 全局最大逐位差 = ', maxd
  print '(A,ES11.2)', '  往返 CrvMatrixR->ExtractCrv 还原误差 = ', rt
  if(maxd==0.0d0) print '(A)', '*** BeamDyn BD_CrvExtractCrv C++ 逐位复现 bit-identical ***'
contains
  subroutine ExtractCrv_F(R,cc)   ! 复制 BeamDyn 原版(去掉错误检查)
    real(8),intent(in)::R(3,3); real(8),intent(out)::cc(3)
    real(8)::pivot(4),sm(0:3),em,Rr(3,3); integer::i
    Rr=R
    pivot=(/Rr(1,1)+Rr(2,2)+Rr(3,3),Rr(1,1),Rr(2,2),Rr(3,3)/)
    i=maxloc(pivot,1)-1
    select case(i)
    case(3); sm(0)=Rr(2,1)-Rr(1,2);sm(1)=Rr(1,3)+Rr(3,1);sm(2)=Rr(2,3)+Rr(3,2);sm(3)=1.0d0-Rr(1,1)-Rr(2,2)+Rr(3,3)
    case(2); sm(0)=Rr(1,3)-Rr(3,1);sm(1)=Rr(1,2)+Rr(2,1);sm(2)=1.0d0-Rr(1,1)+Rr(2,2)-Rr(3,3);sm(3)=Rr(2,3)+Rr(3,2)
    case(1); sm(0)=Rr(3,2)-Rr(2,3);sm(1)=1.0d0+Rr(1,1)-Rr(2,2)-Rr(3,3);sm(2)=Rr(1,2)+Rr(2,1);sm(3)=Rr(1,3)+Rr(3,1)
    case(0); sm(0)=1.0d0+Rr(1,1)+Rr(2,2)+Rr(3,3);sm(1)=Rr(3,2)-Rr(2,3);sm(2)=Rr(1,3)-Rr(3,1);sm(3)=Rr(2,1)-Rr(1,2)
    end select
    em=sm(0)+sign(2.0d0*sqrt(sm(i)),sm(0))
    em=4.0d0/em
    cc=em*sm(1:3)
  end subroutine
  subroutine BD_CrvMatrixR(cc,Rr)
    real(8),intent(in)::cc(3); real(8),intent(out)::Rr(3,3)
    real(8)::c0,c1,c2,c3,tr0
    c1=cc(1)/4.0d0;c2=cc(2)/4.0d0;c3=cc(3)/4.0d0
    c0=0.5d0*(1.0d0-c1*c1-c2*c2-c3*c3); tr0=1.0d0-c0; tr0=2.0d0/(tr0*tr0)
    Rr(1,1)=tr0*(c1*c1+c0*c0)-1.0d0;Rr(2,1)=tr0*(c1*c2+c0*c3);Rr(3,1)=tr0*(c1*c3-c0*c2)
    Rr(1,2)=tr0*(c1*c2-c0*c3);Rr(2,2)=tr0*(c2*c2+c0*c0)-1.0d0;Rr(3,2)=tr0*(c2*c3+c0*c1)
    Rr(1,3)=tr0*(c1*c3+c0*c2);Rr(2,3)=tr0*(c2*c3-c0*c1);Rr(3,3)=tr0*(c3*c3+c0*c0)-1.0d0
  end subroutine
end program
