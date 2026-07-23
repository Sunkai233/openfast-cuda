! morison_drag_test.f90 — 对照: HydroDyn Morison 拖曳力(横向+轴向) Fortran vs C++。
program morison_drag_test
  use iso_c_binding
  implicit none
  integer,parameter :: ReKi=c_double
  real(ReKi),parameter :: pi=3.141592653589793_ReKi
  interface
    subroutine adk_morison_drag(vrel,Ak,kkt,kk,Cd,AxCd,WtrDens,RMG,dRdl_p,f_hydro) bind(C,name='adk_morison_drag')
      use iso_c_binding
      real(c_double) :: vrel(*),Ak(*),kkt(*),kk(*),f_hydro(*)
      real(c_double),value :: Cd,AxCd,WtrDens,RMG,dRdl_p
    end subroutine
  end interface
  real(ReKi) :: vrel(3),kk(3),Ak(3,3),kkt(3,3),Cd,AxCd,WtrDens,RMG,dRdl_p
  real(ReKi) :: fF(3),fC(9),maxd,nrm
  integer :: i,j,cs
  Cd=1.0_ReKi; AxCd=0.5_ReKi; WtrDens=1025.0_ReKi; RMG=3.0_ReKi; dRdl_p=0.05_ReKi
  maxd=0.0_ReKi
  do cs=1,4
    ! 不同轴向 + 相对速度
    kk=(/0.2_ReKi*cs, 0.3_ReKi, 1.0_ReKi/); nrm=sqrt(kk(1)**2+kk(2)**2+kk(3)**2); kk=kk/nrm
    do i=1,3; do j=1,3
      kkt(i,j)=kk(i)*kk(j)
      if(i==j) then; Ak(i,j)=1.0_ReKi-kkt(i,j); else; Ak(i,j)=-kkt(i,j); end if
    end do; end do
    vrel=(/1.5_ReKi-0.2_ReKi*cs, -0.8_ReKi, 0.6_ReKi/)
    call Drag_F(vrel,Ak,kkt,kk,Cd,AxCd,WtrDens,RMG,dRdl_p, fF)
    call adk_morison_drag(vrel,Ak,kkt,kk,Cd,AxCd,WtrDens,RMG,dRdl_p, fC)
    do i=1,3; maxd=max(maxd,abs(fF(i)-fC(i))); end do
    print '(A,I1,A,3ES13.5)','case',cs,' f_hydro=',fF
  end do
  print '(A,ES11.2)','Morison 拖曳力(横向+轴向) 最大逐位差 = ',maxd
  if(maxd==0.0_ReKi) print '(A)','*** HydroDyn Morison 拖曳力(Morison方程主体) C++ 逐位复现 bit-identical ***'
contains
  subroutine Drag_F(vrel,Ak,kkt,kk,Cd,AxCd,WtrDens,RMG,dRdl_p, f_hydro)
    real(ReKi),intent(in)::vrel(3),Ak(3,3),kkt(3,3),kk(3),Cd,AxCd,WtrDens,RMG,dRdl_p
    real(ReKi),intent(out)::f_hydro(3)
    real(ReKi)::vec(3)
    vec=matmul(Ak,vrel)
    f_hydro = Cd*WtrDens*RMG*TwoNorm(vec)*vec  +  &
              0.5*AxCd*WtrDens*pi*RMG*dRdl_p * abs(dot_product(kk,vrel)) * matmul(kkt,vrel)
  end subroutine
  function TwoNorm(v) result(n)
    real(ReKi),intent(in)::v(3); real(ReKi)::n
    n=sqrt(v(1)*v(1)+v(2)*v(2)+v(3)*v(3))
  end function
end program
