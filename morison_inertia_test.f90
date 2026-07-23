! morison_inertia_test.f90 — 对照: HydroDyn Morison 惯性力(附加质量+FK) Fortran vs C++。
program morison_inertia_test
  use iso_c_binding
  implicit none
  integer,parameter :: ReKi=c_double
  real(ReKi),parameter :: pi=3.141592653589793_ReKi
  interface
    subroutine adk_morison_inertia(FA,FDynP,Ak,kkt,kk,Ca,Cp,AxCa,AxCp,WtrDens,RMG,dRdl_p,dRdl_pp,f_hydro) &
       bind(C,name='adk_morison_inertia')
      use iso_c_binding
      real(c_double) :: FA(*),Ak(*),kkt(*),kk(*),f_hydro(*)
      real(c_double),value :: FDynP,Ca,Cp,AxCa,AxCp,WtrDens,RMG,dRdl_p,dRdl_pp
    end subroutine
  end interface
  real(ReKi) :: FA(3),kk(3),Ak(3,3),kkt(3,3),FDynP,Ca,Cp,AxCa,AxCp,WtrDens,RMG,dRdl_p,dRdl_pp
  real(ReKi) :: fF(3),fC(3),maxd,nrm
  integer :: i,j,cs
  Ca=1.0_ReKi; Cp=1.0_ReKi; AxCa=0.5_ReKi; AxCp=0.6_ReKi; WtrDens=1025.0_ReKi
  RMG=3.0_ReKi; dRdl_p=0.05_ReKi; dRdl_pp=0.02_ReKi
  maxd=0.0_ReKi
  do cs=1,4
    kk=(/0.2_ReKi*cs, 0.3_ReKi, 1.0_ReKi/); nrm=sqrt(kk(1)**2+kk(2)**2+kk(3)**2); kk=kk/nrm
    do i=1,3; do j=1,3
      kkt(i,j)=kk(i)*kk(j)
      if(i==j) then; Ak(i,j)=1.0_ReKi-kkt(i,j); else; Ak(i,j)=-kkt(i,j); end if
    end do; end do
    FA=(/0.8_ReKi-0.1_ReKi*cs, -0.5_ReKi, 0.3_ReKi/); FDynP=1500.0_ReKi-100.0_ReKi*cs
    call Inertia_F(FA,FDynP,Ak,kkt,kk,Ca,Cp,AxCa,AxCp,WtrDens,RMG,dRdl_p,dRdl_pp, fF)
    call adk_morison_inertia(FA,FDynP,Ak,kkt,kk,Ca,Cp,AxCa,AxCp,WtrDens,RMG,dRdl_p,dRdl_pp, fC)
    do i=1,3; maxd=max(maxd,abs(fF(i)-fC(i))); end do
    print '(A,I1,A,3ES13.5)','case',cs,' f_hydro=',fF
  end do
  print '(A,ES11.2)','Morison 惯性力(附加质量+FK) 最大逐位差 = ',maxd
  if(maxd==0.0_ReKi) print '(A)','*** HydroDyn Morison 惯性力(附加质量+Froude-Krylov) C++ 逐位复现 bit-identical ***'
contains
  subroutine Inertia_F(FA,FDynP,Ak,kkt,kk,Ca,Cp,AxCa,AxCp,WtrDens,RMG,dRdl_p,dRdl_pp, f_hydro)
    real(ReKi),intent(in)::FA(3),FDynP,Ak(3,3),kkt(3,3),kk(3),Ca,Cp,AxCa,AxCp,WtrDens,RMG,dRdl_p,dRdl_pp
    real(ReKi),intent(out)::f_hydro(3)
    f_hydro=(Ca+Cp)*WtrDens*pi*RMG*RMG       * matmul(Ak,FA) + &
            2.0*AxCa*WtrDens*pi*RMG*RMG*dRdl_p * matmul(kkt,FA) + &
            2.0*FDynP*AxCp*pi*RMG*dRdl_pp*kk
  end subroutine
end program
