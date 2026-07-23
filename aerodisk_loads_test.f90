! aerodisk_loads_test.f90
! Bit-identical test for AeroDisk load calc from F/M coefficients (ADsk_CalcOutput core).
! Build: gfortran -O2 -ffp-contract=off -fdefault-real-8 aerodisk_loads_test.f90 adk_aerodisk_loads.o -o test -lstdc++
! SiKi = real(4) single; ReKi = real(8) (default real under -fdefault-real-8).
program aerodisk_loads_test
   implicit none
   integer, parameter :: ReKi = kind(1.0)   ! 8-byte
   integer, parameter :: SiKi = 4           ! single

   interface
      subroutine adk_aerodisk_loads(halfRhoA, VRel_xd, RotorRad, C_F, C_M, &
                                    x_hat, y_hat, z_hat, Force, Moment, AeroForce, AeroMoment) &
                 bind(C,name="adk_aerodisk_loads")
         use, intrinsic :: iso_c_binding
         real(c_double), value :: halfRhoA, RotorRad
         real(c_float),  value :: VRel_xd
         real(c_float)  :: C_F(*), C_M(*), x_hat(*), y_hat(*), z_hat(*), Force(*), Moment(*)
         real(c_double) :: AeroForce(*), AeroMoment(*)
      end subroutine
   end interface

   integer :: t, i
   integer(8) :: maxbits, b
   integer(4) :: ia4, ib4
   integer :: ntest
   real(ReKi) :: halfRhoA, RotorRad
   real(SiKi) :: VRel_xd, C_F(3), C_M(3), x_hat(3), y_hat(3), z_hat(3)
   real(SiKi) :: ForceF(3), MomentF(3), ForceC(3), MomentC(3)
   real(ReKi) :: AeroFf(3), AeroMf(3), AeroFc(3), AeroMc(3)

   maxbits = 0; ntest = 0

   do t = 1, 6
      select case (t)
      case (1)
         halfRhoA=72000.0_ReKi; RotorRad=63.0_ReKi; VRel_xd=11.4_SiKi
         C_F=(/0.85_SiKi, 0.02_SiKi, -0.01_SiKi/); C_M=(/0.05_SiKi, 0.003_SiKi, 0.001_SiKi/)
         x_hat=(/1.0_SiKi,0.0_SiKi,0.0_SiKi/); y_hat=(/0.0_SiKi,1.0_SiKi,0.0_SiKi/); z_hat=(/0.0_SiKi,0.0_SiKi,1.0_SiKi/)
      case (2)
         halfRhoA=80000.5_ReKi; RotorRad=89.17_ReKi; VRel_xd=8.0_SiKi
         C_F=(/0.7234_SiKi, -0.0512_SiKi, 0.0331_SiKi/); C_M=(/0.0678_SiKi, -0.0021_SiKi, 0.0044_SiKi/)
         x_hat=(/0.9962_SiKi,0.0872_SiKi,0.0_SiKi/); y_hat=(/-0.0872_SiKi,0.9962_SiKi,0.0_SiKi/); z_hat=(/0.0_SiKi,0.0_SiKi,1.0_SiKi/)
      case (3)
         halfRhoA=61234.0_ReKi; RotorRad=40.0_ReKi; VRel_xd=25.0_SiKi
         C_F=(/0.55_SiKi, 0.11_SiKi, -0.07_SiKi/); C_M=(/0.033_SiKi, 0.012_SiKi, -0.009_SiKi/)
         x_hat=(/0.7071_SiKi,0.7071_SiKi,0.0_SiKi/); y_hat=(/-0.5_SiKi,0.5_SiKi,0.7071_SiKi/); z_hat=(/0.5_SiKi,-0.5_SiKi,0.7071_SiKi/)
      case (4)
         halfRhoA=95000.0_ReKi; RotorRad=120.0_ReKi; VRel_xd=3.2_SiKi
         C_F=(/0.92_SiKi, 0.0_SiKi, 0.0_SiKi/); C_M=(/0.08_SiKi, 0.0_SiKi, 0.0_SiKi/)
         x_hat=(/0.866_SiKi,0.0_SiKi,0.5_SiKi/); y_hat=(/0.0_SiKi,1.0_SiKi,0.0_SiKi/); z_hat=(/-0.5_SiKi,0.0_SiKi,0.866_SiKi/)
      case (5)
         halfRhoA=50000.0_ReKi; RotorRad=63.0_ReKi; VRel_xd=15.5_SiKi
         C_F=(/0.6123_SiKi, -0.0834_SiKi, 0.0456_SiKi/); C_M=(/0.0512_SiKi, 0.0078_SiKi, -0.0033_SiKi/)
         x_hat=(/0.9848_SiKi,0.1736_SiKi,0.0_SiKi/); y_hat=(/-0.1736_SiKi,0.9848_SiKi,0.0_SiKi/); z_hat=(/0.0_SiKi,0.0_SiKi,1.0_SiKi/)
      case (6)
         halfRhoA=72000.0_ReKi; RotorRad=63.0_ReKi; VRel_xd=0.0_SiKi
         C_F=(/0.85_SiKi, 0.02_SiKi, -0.01_SiKi/); C_M=(/0.05_SiKi, 0.003_SiKi, 0.001_SiKi/)
         x_hat=(/1.0_SiKi,0.0_SiKi,0.0_SiKi/); y_hat=(/0.0_SiKi,1.0_SiKi,0.0_SiKi/); z_hat=(/0.0_SiKi,0.0_SiKi,1.0_SiKi/)
      end select

      call loads_ref(halfRhoA, VRel_xd, RotorRad, C_F, C_M, x_hat, y_hat, z_hat, &
                     ForceF, MomentF, AeroFf, AeroMf)
      ForceC=0; MomentC=0; AeroFc=0; AeroMc=0
      call adk_aerodisk_loads(halfRhoA, VRel_xd, RotorRad, C_F, C_M, x_hat, y_hat, z_hat, &
                              ForceC, MomentC, AeroFc, AeroMc)

      do i = 1, 3
         ! single comparisons
         ia4 = transfer(ForceF(i),  ia4); ib4 = transfer(ForceC(i),  ib4)
         b = abs(int(ia4,8)-int(ib4,8)); if (b > maxbits) maxbits = b; ntest=ntest+1
         ia4 = transfer(MomentF(i), ia4); ib4 = transfer(MomentC(i), ib4)
         b = abs(int(ia4,8)-int(ib4,8)); if (b > maxbits) maxbits = b; ntest=ntest+1
         ! double comparisons
         b = bitdiff8(AeroFf(i), AeroFc(i)); if (b > maxbits) maxbits = b; ntest=ntest+1
         b = bitdiff8(AeroMf(i), AeroMc(i)); if (b > maxbits) maxbits = b; ntest=ntest+1
      end do
   end do

   print '(A,I0,A,I0,A)', "AeroDisk loads (F/M + global proj)  max ULP bit-diff = ", maxbits, "  (", ntest, " values)"
   if (maxbits == 0) then
      print '(A)', "RESULT: BIT-IDENTICAL"
   else
      print '(A)', "RESULT: MISMATCH"
   end if

contains

   integer(8) function bitdiff8(a, b)
      real(ReKi), intent(in) :: a, b
      integer(8) :: ia, ib
      ia = transfer(a, ia)
      ib = transfer(b, ib)
      bitdiff8 = abs(ia - ib)
   end function

   ! Reference: verbatim core of ADsk_CalcOutput load section
   subroutine loads_ref(halfRhoA, VRel_xd, RotorRad, C_F, C_M, x_hat, y_hat, z_hat, &
                        Force, Moment, AeroForce, AeroMoment)
      real(ReKi), intent(in) :: halfRhoA, RotorRad
      real(SiKi), intent(in) :: VRel_xd, C_F(3), C_M(3), x_hat(3), y_hat(3), z_hat(3)
      real(SiKi), intent(out) :: Force(3), Moment(3)
      real(ReKi), intent(out) :: AeroForce(3), AeroMoment(3)
      real(SiKi) :: tmp1
      tmp1 = real(halfRhoA,SiKi) * VRel_xd * VRel_xd
      Force(1:3)  = tmp1 * C_F(1:3)
      Moment(1:3) = tmp1 * real(RotorRad,SiKi) * C_M(1:3)
      AeroForce(1:3)  = Force(1)*x_hat + Force(2)*y_hat + Force(3)*z_hat
      AeroMoment(1:3) = Moment(1)*x_hat + Moment(2)*y_hat + Moment(3)*z_hat
   end subroutine

end program aerodisk_loads_test
