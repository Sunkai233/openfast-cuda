! bd_compose_test.f90 — 对照: BeamDyn 原版 BD_CrvCompose 逻辑(Fortran) vs C++ adk_bd_crvcompose。
program bd_compose_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_crvcompose(rr,pp,qq,flag) bind(C,name='adk_bd_crvcompose')
      use iso_c_binding
      real(c_double) :: rr(*),pp(*),qq(*)
      integer(c_int),value :: flag
    end subroutine
  end interface
  real(8) :: pp(3),qq(3),rf(3),rc(3),maxd,dloc
  integer :: k,f
  maxd=0.0d0
  print '(A)', '  flag  case   max|rf-rc|'
  do f=0,3
    do k=1,4
      pp = (/ 0.15d0*k, -0.08d0*k, 0.22d0*k /)
      qq = (/ -0.11d0*k, 0.19d0*k, -0.06d0*k /)
      call Compose_F(rf, pp, qq, f)
      call adk_bd_crvcompose(rc, pp, qq, f)
      dloc = max(abs(rf(1)-rc(1)), abs(rf(2)-rc(2)), abs(rf(3)-rc(3)))
      maxd = max(maxd, dloc)
      print '(I5,I6,ES16.2)', f, k, dloc
    end do
  end do
  print '(A,ES11.2)', 'BD_CrvCompose 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn BD_CrvCompose (Wiener-Milenkovic 旋转组合) C++ 逐位复现 bit-identical ***'
contains
  subroutine Compose_F(rr, pp, qq, flag)   ! 复制 BeamDyn 原版 BD_CrvCompose
    real(8),intent(out) :: rr(3)
    real(8),intent(in)  :: pp(3),qq(3)
    integer,intent(in)  :: flag
    real(8) :: p(3),q(3),pp0,qq0,D1,D2,tr1,c(3)
    select case(flag)
    case(0); p=pp;  q=qq
    case(1); p=pp;  q=-qq
    case(2); p=-pp; q=qq
    case(3); p=-pp; q=-qq
    end select
    pp0 = 2.0d0 - dot_product(p,p)/8.0d0
    qq0 = 2.0d0 - dot_product(q,q)/8.0d0
    D1 = (4.0d0-pp0)*(4.0d0-qq0)
    D2 = pp0*qq0 - dot_product(p,q)
    if(D2 >= 0.0d0) then; tr1 = 4.0d0/(D1+D2); else; tr1 = -4.0d0/(D1-D2); end if
    c(1)=p(2)*q(3)-p(3)*q(2); c(2)=p(3)*q(1)-p(1)*q(3); c(3)=p(1)*q(2)-p(2)*q(1)
    rr = tr1*(qq0*p + pp0*q + c)
  end subroutine
end program
