! bd_diffmtc_test.f90 — 对照: BeamDyn 原版 BD_diffmtc 逻辑(Fortran) vs C++ adk_bd_diffmtc。
program bd_diffmtc_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_diffmtc(N,GLL,QPtN,nqp,Shp,ShpDer) bind(C,name='adk_bd_diffmtc')
      use iso_c_binding
      integer(c_int),value :: N,nqp
      real(c_double) :: GLL(*),QPtN(*),Shp(*),ShpDer(*)
    end subroutine
  end interface
  integer,parameter :: N=5, nqp=6
  real(8) :: GLL(N), QPtN(nqp)
  real(8) :: ShpF(N,nqp),ShpDerF(N,nqp), ShpC(N*nqp),ShpDerC(N*nqp), maxd
  integer :: l,j
  real(8) :: s37
  s37 = sqrt(3.0d0/7.0d0)
  GLL  = (/ -1.0d0, -s37, 0.0d0, s37, 1.0d0 /)              ! N=5 GLL 节点
  QPtN = (/ -0.9d0, -0.5d0, -0.1d0, 0.3d0, 0.7d0, 1.0d0 /)   ! 含端点 1.0 测特例
  call diffmtc_F(N, GLL, QPtN, nqp, ShpF, ShpDerF)
  call adk_bd_diffmtc(N, GLL, QPtN, nqp, ShpC, ShpDerC)
  maxd = 0.0d0
  do j=1,nqp; do l=1,N
    maxd = max(maxd, abs(ShpF(l,j)    - ShpC((j-1)*N+l)))
    maxd = max(maxd, abs(ShpDerF(l,j) - ShpDerC((j-1)*N+l)))
  end do; end do
  print '(A,ES11.2)', 'BD_diffmtc (Shp+ShpDer, 5节点×6求积点) 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn BD_diffmtc (Legendre 谱元形函数+导数) C++ 逐位复现 bit-identical ***'
contains
  subroutine diffmtc_F(nodes_per_elem,GLL_nodes,QPtN,nqp,Shp,ShpDer)   ! 复制 BeamDyn 原版
    integer,intent(in)::nodes_per_elem,nqp
    real(8),intent(in)::GLL_nodes(:),QPtN(:)
    real(8),intent(inout)::Shp(:,:),ShpDer(:,:)
    real(8)::dnum,den
    real(8),parameter::eps=sqrt(epsilon(eps))
    integer::l,j,i,k
    Shp=0.0d0; ShpDer=0.0d0
    do j=1,nqp; do l=1,nodes_per_elem
      if((abs(QPtN(j)-1.).le.eps).and.(l.eq.nodes_per_elem)) then
        ShpDer(l,j)=real((nodes_per_elem)*(nodes_per_elem-1),8)/4.0d0
      elseif((abs(QPtN(j)+1.).le.eps).and.(l.eq.1)) then
        ShpDer(l,j)=-real((nodes_per_elem)*(nodes_per_elem-1),8)/4.0d0
      elseif(abs(QPtN(j)-GLL_nodes(l)).le.eps) then
        ShpDer(l,j)=0.0d0
      else
        ShpDer(l,j)=0.0d0; den=1.0d0
        do i=1,nodes_per_elem
          if(i.ne.l) den=den*(GLL_nodes(l)-GLL_nodes(i))
          dnum=1.0d0
          do k=1,nodes_per_elem
            if((k.ne.l).and.(k.ne.i).and.(i.ne.l)) then; dnum=dnum*(QPtN(j)-GLL_nodes(k))
            elseif(i.eq.l) then; dnum=0.0d0; endif
          enddo
          ShpDer(l,j)=ShpDer(l,j)+dnum
        enddo
        ShpDer(l,j)=ShpDer(l,j)/den
      endif
    enddo; enddo
    do j=1,nqp; do l=1,nodes_per_elem
      if(abs(QPtN(j)-GLL_nodes(l)).le.eps) then
        Shp(l,j)=1.0d0
      else
        dnum=1.0d0; den=1.0d0
        do k=1,nodes_per_elem
          if(k.ne.l) then; den=den*(GLL_nodes(l)-GLL_nodes(k)); dnum=dnum*(QPtN(j)-GLL_nodes(k)); endif
        enddo
        Shp(l,j)=dnum/den
      endif
    enddo; enddo
  end subroutine
end program
