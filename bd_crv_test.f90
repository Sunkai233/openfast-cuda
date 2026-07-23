! bd_crv_test.f90 — 对照: BeamDyn 原版 BD_CrvMatrixR 逻辑(Fortran) vs C++ adk_bd_crvmatrixr。
program bd_crv_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_crvmatrixr(cc,Rr) bind(C,name='adk_bd_crvmatrixr')
      use iso_c_binding
      real(c_double) :: cc(*), Rr(*)
    end subroutine
  end interface
  real(8) :: cc(3), Rf(3,3), Rc(9), maxd, dloc
  integer :: k,i,j
  maxd = 0.0d0
  print '(A)', '  case   cc(1..3)                       max|Rf-Rc|'
  do k=1,6
    cc = (/ 0.13d0*k, -0.07d0*k, 0.21d0*k /)   ! 代表性 Wiener-Milenkovic 旋转参数
    call CrvR_F(cc, Rf)
    call adk_bd_crvmatrixr(cc, Rc)
    dloc = 0.0d0
    do j=1,3; do i=1,3
      dloc = max(dloc, abs(Rf(i,j) - Rc((j-1)*3 + i)))
    end do; end do
    maxd = max(maxd, dloc)
    print '(I5,3F9.4,ES16.2)', k, cc, dloc
  end do
  print '(A,ES11.2)', 'BD_CrvMatrixR 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn BD_CrvMatrixR (Wiener-Milenkovic->旋转矩阵) C++ 逐位复现 bit-identical ***'
contains
  subroutine CrvR_F(cc, Rr)   ! 复制 BeamDyn 原版 BD_CrvMatrixR
    real(8),intent(in)  :: cc(3)
    real(8),intent(out) :: Rr(3,3)
    real(8) :: c0,c1,c2,c3,tr0
    c1=cc(1)/4.0d0; c2=cc(2)/4.0d0; c3=cc(3)/4.0d0
    c0=0.5d0*(1.0d0-c1*c1-c2*c2-c3*c3)
    tr0=1.0d0-c0; tr0=2.0d0/(tr0*tr0)
    Rr(1,1)=tr0*(c1*c1+c0*c0)-1.0d0; Rr(2,1)=tr0*(c1*c2+c0*c3);     Rr(3,1)=tr0*(c1*c3-c0*c2)
    Rr(1,2)=tr0*(c1*c2-c0*c3);       Rr(2,2)=tr0*(c2*c2+c0*c0)-1.0d0; Rr(3,2)=tr0*(c2*c3+c0*c1)
    Rr(1,3)=tr0*(c1*c3+c0*c2);       Rr(2,3)=tr0*(c2*c3-c0*c1);     Rr(3,3)=tr0*(c3*c3+c0*c0)-1.0d0
  end subroutine
end program
