! bd_assemble_test.f90 — 对照: BeamDyn 原版 BD_AssembleStiffK/RHS 全局组装 vs C++。
program bd_assemble_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_assemblek(Ne,Ng,tid,ElemK,GlobalK) bind(C,name='adk_bd_assemblek')
      use iso_c_binding
      integer(c_int),value :: Ne,Ng,tid
      real(c_double) :: ElemK(*),GlobalK(*)
    end subroutine
    subroutine adk_bd_assemblerhs(Ne,tid,ElemRHS,GlobalRHS) bind(C,name='adk_bd_assemblerhs')
      use iso_c_binding
      integer(c_int),value :: Ne,tid
      real(c_double) :: ElemRHS(*),GlobalRHS(*)
    end subroutine
  end interface
  integer,parameter :: Ne=3, Ng=5, D=6
  real(8) :: ElemK(D,Ne,D,Ne), ElemRHS(D,Ne)
  real(8) :: GKF(D,Ng,D,Ng),GKC(D*Ng*D*Ng), GRF(D,Ng),GRC(D*Ng), maxd
  integer :: s,e,tid,d1,d2,i,j
  s=7
  do j=1,Ne; do d2=1,D; do i=1,Ne; do d1=1,D
    s=mod(s*1103515245+12345,2147483647); ElemK(d1,i,d2,j)=real(mod(s,1000),8)
  end do; end do; end do; end do
  do i=1,Ne; do d1=1,D
    s=mod(s*1103515245+12345,2147483647); ElemRHS(d1,i)=real(mod(s,1000),8)
  end do; end do
  GKF=0.0d0; GRF=0.0d0; GKC=0.0d0; GRC=0.0d0
  do e=1,2
    tid=(e-1)*2                       ! elem1 偏移0, elem2 偏移2(共享节点3)
    do j=1,Ne; do d2=1,D; do i=1,Ne
      GKF(:,i+tid,d2,j+tid)=GKF(:,i+tid,d2,j+tid)+ElemK(:,i,d2,j)
    end do; end do; end do
    do i=1,Ne; GRF(:,i+tid)=GRF(:,i+tid)+ElemRHS(:,i); end do
    call adk_bd_assemblek(Ne,Ng,tid,ElemK,GKC)
    call adk_bd_assemblerhs(Ne,tid,ElemRHS,GRC)
  end do
  maxd=0.0d0
  do j=1,Ng; do d2=1,D; do i=1,Ng; do d1=1,D
    maxd=max(maxd, abs(GKF(d1,i,d2,j)-GKC((d1)+(i-1)*6+(d2-1)*6*Ng+(j-1)*6*Ng*6)))
  end do; end do; end do; end do
  do i=1,Ng; do d1=1,D
    maxd=max(maxd, abs(GRF(d1,i)-GRC((d1)+(i-1)*6)))
  end do; end do
  print '(A,ES11.2)', 'BD 全局组装(2单元共享节点 GlobalK+GlobalRHS) 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn BD_AssembleStiffK+RHS global assembly bit-identical ***'
end program
