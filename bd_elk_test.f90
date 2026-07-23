! bd_elk_test.f90 — 对照: BeamDyn 原版 BD_ElementMatrixGA2 单元刚度组装 vs C++ adk_bd_elk。
program bd_elk_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_bd_elk(N,Q,Qe,Ki,Pe,Oe,Stif,SSJ,SSD,SDSDJ,elk) bind(C,name='adk_bd_elk')
      use iso_c_binding
      integer(c_int),value :: N,Q
      real(c_double) :: Qe(*),Ki(*),Pe(*),Oe(*),Stif(*),SSJ(*),SSD(*),SDSDJ(*),elk(*)
    end subroutine
  end interface
  integer,parameter :: N=3, Q=4, D=6
  real(8) :: Qe(D,D,Q),Ki(D,D,Q),Pe(D,D,Q),Oe(D,D,Q),Stif(D,D,Q)
  real(8) :: SSJ(Q,N,N),SSD(Q,N,N),SDSDJ(Q,N,N)
  real(8) :: elkF(D,N,D,N), elkC(D*N*D*N), maxd
  integer :: d1,d2,i,j,kq, s
  s=1
  call fill(Qe);call fill(Ki);call fill(Pe);call fill(Oe);call fill(Stif)
  call fillw(SSJ);call fillw(SSD);call fillw(SDSDJ)
  ! Fortran 组装(复制 BD_ElementMatrixGA2 的 elk 部分)
  do j=1,N; do d2=1,D; do i=1,N; do d1=1,D
    elkF(d1,i,d2,j)=0.0d0
    do kq=1,Q; elkF(d1,i,d2,j)=elkF(d1,i,d2,j)+(Qe(d1,d2,kq)+Ki(d1,d2,kq))*SSJ(kq,i,j); end do
    do kq=1,Q; elkF(d1,i,d2,j)=elkF(d1,i,d2,j)+ Pe(d1,d2,kq)*SSD(kq,i,j); end do
    do kq=1,Q; elkF(d1,i,d2,j)=elkF(d1,i,d2,j)+ Oe(d1,d2,kq)*SSD(kq,j,i); end do
    do kq=1,Q; elkF(d1,i,d2,j)=elkF(d1,i,d2,j)+ Stif(d1,d2,kq)*SDSDJ(kq,i,j); end do
  end do; end do; end do; end do
  call adk_bd_elk(N,Q,Qe,Ki,Pe,Oe,Stif,SSJ,SSD,SDSDJ,elkC)
  maxd=0.0d0
  do j=1,N; do d2=1,D; do i=1,N; do d1=1,D
    maxd=max(maxd, abs(elkF(d1,i,d2,j)-elkC((d1)+(i-1)*6+(d2-1)*6*N+(j-1)*6*N*6)))
  end do; end do; end do; end do
  print '(A,I0,A,ES11.2)', 'BD 单元刚度矩阵 elk (', D*N*D*N, ' 元素) 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** BeamDyn BD_ElementMatrixGA2 elk assembly bit-identical ***'
contains
  subroutine fill(A)
    real(8),intent(out)::A(D,D,Q); integer::a1,a2,aq
    do aq=1,Q; do a2=1,D; do a1=1,D
      s=mod(s*1103515245+12345,2147483647)
      A(a1,a2,aq)=(real(mod(s,2000),8)/1000.0d0-1.0d0)*1.0d4
    end do; end do; end do
  end subroutine
  subroutine fillw(W)
    real(8),intent(out)::W(Q,N,N); integer::w1,w2,wq
    do w2=1,N; do w1=1,N; do wq=1,Q
      s=mod(s*1103515245+12345,2147483647)
      W(wq,w1,w2)=real(mod(s,2000),8)/2000.0d0
    end do; end do; end do
  end subroutine
end program
