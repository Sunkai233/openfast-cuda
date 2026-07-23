! bd_oepeqe_test.f90 — 对照: BeamDyn 原版 Calc_Oe_Pe_Qe 逻辑 vs C++ adk_bd_calc_oepeqe。
program bd_oepeqe_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_calc_oepeqe(RR0,Stif,E1,Fc,cet,k1s,Oe,Pe,Qe) bind(C,name='adk_bd_calc_oepeqe')
      use iso_c_binding
      real(c_double) :: RR0(*),Stif(*),E1(*),Fc(*),Oe(*),Pe(*),Qe(*)
      real(c_double),value :: cet,k1s
    end subroutine
  end interface
  real(8) :: RR0(3,3),Stif(6,6),E1(3),Fc(6),cet,k1s
  real(8) :: OeF(6,6),PeF(6,6),QeF(6,6), OeC(36),PeC(36),QeC(36), maxd
  integer :: i,j
  call BD_CrvMatrixR((/0.06d0,-0.09d0,0.11d0/), RR0)
  Stif=0.0d0; do i=1,6; do j=1,6; Stif(i,j)=1.0d5*(i+0.3d0*j); end do; end do  ! 一般 6×6 刚度
  E1=(/0.013d0,0.021d0,1.004d0/)
  Fc=(/4.7d4,2.4d5,2.8d4, 4.4d4,-9.4d4,3.6d4/)
  cet=7.0d6; k1s=0.0042d0
  call OePeQe_F(RR0,Stif,E1,Fc,cet,k1s, OeF,PeF,QeF)
  call adk_bd_calc_oepeqe(RR0,Stif,E1,Fc,cet,k1s, OeC,PeC,QeC)
  maxd=0.0d0
  do j=1,6; do i=1,6
    maxd=max(maxd, abs(OeF(i,j)-OeC((j-1)*6+i)), abs(PeF(i,j)-PeC((j-1)*6+i)), abs(QeF(i,j)-QeC((j-1)*6+i)))
  end do; end do
  print '(A,ES11.2)', 'BD Calc_Oe_Pe_Qe (弹性雅可比 Oe/Pe/Qe 各6×6) 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn Calc_Oe_Pe_Qe (GEBT 弹性内力雅可比) C++ 逐位复现 bit-identical ***'
contains
  subroutine OePeQe_F(RR0,Stif,E1,Fc,cet,k1s, Oe,Pe,Qe)   ! 复制 BeamDyn 原版
    real(8),intent(in)::RR0(3,3),Stif(6,6),E1(3),Fc(6),cet,k1s
    real(8),intent(out)::Oe(6,6),Pe(6,6),Qe(6,6)
    real(8)::Wrk33(3,3),tildeE(3,3),C21(3,3),epsi(3,3),mu(3,3)
    Wrk33 = OuterProduct(RR0(1:3,3), RR0(1:3,3))
    C21   = Stif(4:6,1:3) + cet*k1s*Wrk33
    tildeE= SkewSymMat(E1)
    epsi  = matmul(Stif(1:3,1:3),tildeE)
    mu    = matmul(C21,tildeE)
    Oe=0.0d0; Oe(1:3,4:6)=epsi - SkewSymMat(Fc(1:3)); Oe(4:6,4:6)=mu - SkewSymMat(Fc(4:6))
    Pe=0.0d0; Pe(4:6,1:3)=transpose(epsi)+SkewSymMat(Fc(1:3)); Pe(4:6,4:6)=transpose(mu)
    Qe=0.0d0; Qe(4:6,4:6)=-matmul(tildeE,Oe(1:3,4:6))
  end subroutine
  function SkewSymMat(x) result(S)
    real(8),intent(in)::x(3); real(8)::S(3,3)
    S(1,1)=0.0d0; S(1,2)=-x(3); S(1,3)= x(2)
    S(2,1)= x(3); S(2,2)=0.0d0; S(2,3)=-x(1)
    S(3,1)=-x(2); S(3,2)= x(1); S(3,3)=0.0d0
  end function
  function OuterProduct(a,b) result(P)
    real(8),intent(in)::a(3),b(3); real(8)::P(3,3); integer::i,j
    do j=1,3; do i=1,3; P(i,j)=a(i)*b(j); end do; end do
  end function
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
