! bd_fcfd_test.f90 — 对照: BeamDyn 原版 Calc_Fc_Fd 逻辑(Fortran) vs C++ adk_bd_calc_fcfd。
program bd_fcfd_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_calc_fcfd(RR0,uuu,E10,E1,kappa,Stif0,Stif,Fc,Fd,cet,k1s) bind(C,name='adk_bd_calc_fcfd')
      use iso_c_binding
      real(c_double) :: RR0(*),uuu(*),E10(*),E1(*),kappa(*),Stif0(*),Stif(*),Fc(*),Fd(*)
      real(c_double) :: cet,k1s
    end subroutine
  end interface
  real(8) :: RR0(3,3),uuu(6),E10(3),E1(3),kappa(3),Stif0(6,6),Stif(6,6)
  real(8) :: FcF(6),FdF(6),cetF,k1sF, FcC(6),FdC(6),cetC,k1sC, maxd
  integer :: i,j
  ! 合成代表性输入
  call BD_CrvMatrixR((/0.08d0,-0.04d0,0.12d0/), RR0)      ! 参考旋转矩阵
  uuu  = (/0.01d0,0.02d0,0.5d0, 0.10d0,-0.05d0,0.15d0/)   ! 位移+旋转参数
  E10  = (/0.0d0,0.0d0,1.0d0/)                            ! 初始切向(z)
  E1   = (/0.012d0,0.018d0,1.003d0/)                      ! 变形切向
  kappa= (/0.011d0,-0.022d0,0.006d0/)                     ! 曲率
  Stif0=0.0d0; Stif=0.0d0
  do i=1,6; Stif0(i,i)=1.0d6*i; Stif(i,i)=1.0d6*i; end do  ! 截面刚度(对角主)
  Stif0(4,5)=2.0d5; Stif0(5,4)=2.0d5; Stif(1,5)=3.0d5; Stif(5,1)=3.0d5  ! 加耦合项
  call FcFd_F(RR0,uuu,E10,E1,kappa,Stif0,Stif, FcF,FdF,cetF,k1sF)
  call adk_bd_calc_fcfd(RR0,uuu,E10,E1,kappa,Stif0,Stif, FcC,FdC,cetC,k1sC)
  maxd=0.0d0
  do i=1,6; maxd=max(maxd, abs(FcF(i)-FcC(i)), abs(FdF(i)-FdC(i))); end do
  maxd=max(maxd, abs(cetF-cetC), abs(k1sF-k1sC))
  print '(A,6ES12.4)', '  Fc(Fortran)=', FcF
  print '(A,6ES12.4)', '  Fc(C++)    =', FcC
  print '(A,ES11.2)', 'BD Calc_Fc_Fd (GEBT弹性内力 Fc/Fd/cet/k1s) 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn Calc_Fc_Fd (GEBT 弹性内力核心) C++ 逐位复现 bit-identical ***'
contains
  subroutine FcFd_F(RR0,uuu,E10,E1,kappa,Stif0,Stif, Fc,Fd,cet,k1s)   ! 复制 BeamDyn 原版 Calc_Fc_Fd
    real(8),intent(in) :: RR0(3,3),uuu(6),E10(3),E1(3),kappa(3),Stif0(6,6),Stif(6,6)
    real(8),intent(out):: Fc(6),Fd(6),cet,k1s
    real(8):: e1s,eee(6),fff(6),R(3,3),Rx0p(3)
    call BD_CrvMatrixR(uuu(4:6), R)
    Rx0p = matmul(R,E10)
    eee(1:3) = E1(1:3) - Rx0p
    eee(4:6) = kappa(1:3)
    fff(1:6) = matmul(Stif,eee)
    e1s = dot_product(RR0(:,3), eee(1:3))
    k1s = dot_product(RR0(:,3), eee(4:6))
    cet = Stif0(4,4) + Stif0(5,5)
    Fc(1:3) = fff(1:3) + 0.5d0*cet*k1s*k1s*RR0(1:3,3)
    Fc(4:6) = fff(4:6) +       cet*e1s*k1s*RR0(1:3,3)
    Fd(1:3) = 0.0d0
    Fd(4)=Fc(2)*E1(3)-Fc(3)*E1(2); Fd(5)=Fc(3)*E1(1)-Fc(1)*E1(3); Fd(6)=Fc(1)*E1(2)-Fc(2)*E1(1)
  end subroutine
  subroutine BD_CrvMatrixR(cc,Rr)   ! 复制原版(同 bd_crv_test)
    real(8),intent(in)::cc(3); real(8),intent(out)::Rr(3,3)
    real(8)::c0,c1,c2,c3,tr0
    c1=cc(1)/4.0d0;c2=cc(2)/4.0d0;c3=cc(3)/4.0d0
    c0=0.5d0*(1.0d0-c1*c1-c2*c2-c3*c3); tr0=1.0d0-c0; tr0=2.0d0/(tr0*tr0)
    Rr(1,1)=tr0*(c1*c1+c0*c0)-1.0d0;Rr(2,1)=tr0*(c1*c2+c0*c3);Rr(3,1)=tr0*(c1*c3-c0*c2)
    Rr(1,2)=tr0*(c1*c2-c0*c3);Rr(2,2)=tr0*(c2*c2+c0*c0)-1.0d0;Rr(3,2)=tr0*(c2*c3+c0*c1)
    Rr(1,3)=tr0*(c1*c3+c0*c2);Rr(2,3)=tr0*(c2*c3-c0*c1);Rr(3,3)=tr0*(c3*c3+c0*c0)-1.0d0
  end subroutine
end program
