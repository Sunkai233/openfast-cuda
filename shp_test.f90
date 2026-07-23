! shp_test.f90 — 对照: ElastoDyn 原版 SHP 逻辑(Fortran) vs C++ adk_ed_shp,逐位对比。
program shp_test
  use iso_c_binding
  implicit none
  interface
    function adk_ed_shp(Fract,FlexL,ModShpAry,n,Deriv) bind(C,name='adk_ed_shp')
      use iso_c_binding
      real(c_double),value :: Fract,FlexL
      real(c_double) :: ModShpAry(*)
      integer(c_int),value :: n,Deriv
      real(c_double) :: adk_ed_shp
    end function
  end interface
  real(8) :: ModShp(5), Fract, FlexL, sf, sc, maxd
  integer :: Deriv, k
  ! 5MW 叶片一阶挥舞模态系数(BldFl1Sh, 2..6 次)
  ModShp = (/0.0622d0, 1.7254d0, -3.2452d0, 4.7131d0, -2.2555d0/)
  FlexL = 61.5d0
  maxd = 0.0d0
  print '(A)', '  Deriv  Fract        Fortran SHP              C++ SHP            |diff|'
  do Deriv=0,2
    do k=1,5
      Fract = k*0.2d0 - 0.1d0
      sf = SHP_F(Fract,FlexL,ModShp,Deriv)
      sc = adk_ed_shp(Fract,FlexL,ModShp,5,Deriv)
      if(abs(sf-sc) > maxd) maxd = abs(sf-sc)
      print '(I5,F8.2,2ES24.15,ES11.2)', Deriv, Fract, sf, sc, abs(sf-sc)
    end do
  end do
  print '(A,ES11.2)', 'SHP 全局最大逐位差 = ', maxd
  if(maxd == 0.0d0) print '(A)', '*** ElastoDyn SHP 模态形状函数 C++ 逐位复现 bit-identical ***'
contains
  function SHP_F(Fract,FlexL,ModShpAry,Deriv) result(SHP)   ! 复制 ElastoDyn 原版 SHP 逻辑
    real(8),intent(in) :: Fract,FlexL,ModShpAry(:)
    integer,intent(in) :: Deriv
    real(8) :: SHP
    integer :: Swtch(0:2),I,J,CoefTmp
    Swtch=0; Swtch(Deriv)=1; SHP=0.0d0
    do I=1,size(ModShpAry)
      J=I+1
      CoefTmp=Swtch(0)+Swtch(1)*J+Swtch(2)*I*J
      if(J==2 .and. Deriv==2) then
        SHP = ModShpAry(I)*CoefTmp/(FlexL**Deriv)
      else
        SHP = SHP + ModShpAry(I)*CoefTmp*(Fract**(J-Deriv))/(FlexL**Deriv)
      end if
    end do
  end function
end program
