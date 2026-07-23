! kane_test.f90 — 对照: ElastoDyn FillAugMat 的 Kane blade 组装(Fortran DOT_PRODUCT) vs C++。
program kane_test
  use iso_c_binding
  implicit none
  interface
    subroutine adk_ed_kane_blade(NB,NPSBE,PV,PA,Mass,FS,MM,DR,Acc,Grav,z2,M,F) bind(C,name='adk_ed_kane_blade')
      use iso_c_binding
      integer(c_int),value :: NB,NPSBE
      real(c_double) :: PV(*),PA(*),Mass(*),FS(*),MM(*),DR(*),Acc(*),z2(*),M(*),F(*)
      real(c_double),value :: Grav
    end subroutine
  end interface
  integer,parameter :: NB=4, NPSBE=3
  real(8) :: PV(3,NPSBE,NB),PA(3,NPSBE,NB),Mass(NB),FS(3,NB),MM(3,NB),DR(NB),Acc(3,NB),z2(3),Grav
  real(8) :: Mf(NPSBE,NPSBE),Ff(NPSBE), Mc(NPSBE*NPSBE),Fc(NPSBE), maxd
  integer :: I,L,J,d
  ! 合成代表性输入(确定性)
  Grav = 9.80665d0; z2 = (/0.0d0, 0.0d0, 1.0d0/)
  do J=1,NB
    Mass(J) = 100.0d0 + J*7.0d0;  DR(J) = 1.5d0 + 0.1d0*J
    do d=1,3
      FS(d,J) = 1000.0d0*sin(0.3d0*J+d) ; MM(d,J) = 500.0d0*cos(0.2d0*J+d); Acc(d,J) = 0.5d0*sin(J+0.5d0*d)
      do I=1,NPSBE
        PV(d,I,J) = sin(0.7d0*I + 0.3d0*J + 0.5d0*d); PA(d,I,J) = cos(0.4d0*I + 0.6d0*J + 0.2d0*d)
      end do
    end do
  end do
  ! Fortran 参考(复制 FillAugMat 的 Kane 组装逻辑)
  Mf = 0.0d0; Ff = 0.0d0
  do J=1,NB
    do L=1,NPSBE
      do I=L,NPSBE
        Mf(I,L) = Mf(I,L) + Mass(J)*DOT_PRODUCT( PV(:,I,J), PV(:,L,J) )
      end do
    end do
    do I=1,NPSBE
      Ff(I) = Ff(I) + DOT_PRODUCT( PV(:,I,J), FS(:,J)*DR(J) - Mass(J)*( Grav*z2 + Acc(:,J) ) ) &
                    + DOT_PRODUCT( PA(:,I,J), MM(:,J)*DR(J) )
    end do
  end do
  ! C++ 内核
  call adk_ed_kane_blade(NB,NPSBE, PV,PA,Mass,FS,MM,DR,Acc, Grav,z2, Mc,Fc)
  ! 对比
  maxd = 0.0d0
  print '(A)', '  === 广义质量矩阵 M(下三角) Fortran vs C++ ==='
  do L=1,NPSBE
    do I=L,NPSBE
      maxd = max(maxd, abs(Mf(I,L)-Mc((I-1)*NPSBE+L)))
      print '(A,I1,A,I1,A,2ES22.13,ES10.1)', '  M(',I,',',L,')=', Mf(I,L), Mc((I-1)*NPSBE+L), abs(Mf(I,L)-Mc((I-1)*NPSBE+L))
    end do
  end do
  print '(A)', '  === 广义力向量 F Fortran vs C++ ==='
  do I=1,NPSBE
    maxd = max(maxd, abs(Ff(I)-Fc(I)))
    print '(A,I1,A,2ES22.13,ES10.1)', '  F(',I,')=', Ff(I), Fc(I), abs(Ff(I)-Fc(I))
  end do
  print '(A,ES11.2)', 'Kane 组装全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** ElastoDyn FillAugMat Kane方程blade组装 C++ 逐位复现 bit-identical ***'
end program
