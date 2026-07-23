! sed_rotordyn_test.f90
! Bit-identical test for SED rotor acceleration (SED_CalcContStateDeriv core, GenDOF=.true.)
! Build: gfortran -O2 -ffp-contract=off -fdefault-real-8 sed_rotordyn_test.f90 adk_sed_rotordyn.o -o test -lstdc++
program sed_rotordyn_test
   implicit none
   integer, parameter :: ReKi = kind(1.0)   ! 8-byte under -fdefault-real-8

   interface
      function adk_sed_rotoraccel(GBoxRatio, GenTrq, HSSBrTrq, Moment, HubX, J_DT) &
               bind(C,name="adk_sed_rotoraccel") result(r)
         use, intrinsic :: iso_c_binding
         real(c_double), value :: GBoxRatio, GenTrq, HSSBrTrq, J_DT
         real(c_double) :: Moment(*), HubX(*)
         real(c_double) :: r
      end function
   end interface

   integer :: t
   integer(8) :: maxbits, b
   real(ReKi) :: GBoxRatio, GenTrq, HSSBrTrq, J_DT, Moment(3), HubX(3)
   real(ReKi) :: accF, accC
   integer :: ntest

   maxbits = 0
   ntest = 0

   do t = 1, 7
      select case (t)
      case (1)
         GBoxRatio=97.0_ReKi; GenTrq=43093.55_ReKi; HSSBrTrq=0.0_ReKi
         Moment=(/4180000.0_ReKi, 12300.0_ReKi, -5400.0_ReKi/)
         HubX=(/1.0_ReKi, 0.0_ReKi, 0.0_ReKi/); J_DT=43702538.0_ReKi
      case (2)
         GBoxRatio=97.0_ReKi; GenTrq=40000.0_ReKi; HSSBrTrq=28116.2_ReKi
         Moment=(/3900000.0_ReKi, -8000.0_ReKi, 1500.0_ReKi/)
         HubX=(/0.9961947_ReKi, 0.0871557_ReKi, 0.0_ReKi/); J_DT=43702538.0_ReKi
      case (3)
         GBoxRatio=1.0_ReKi; GenTrq=0.0_ReKi; HSSBrTrq=0.0_ReKi
         Moment=(/1000.0_ReKi, 2000.0_ReKi, 3000.0_ReKi/)
         HubX=(/0.57735_ReKi, 0.57735_ReKi, 0.57735_ReKi/); J_DT=5000.0_ReKi
      case (4)
         GBoxRatio=50.0_ReKi; GenTrq=12345.678_ReKi; HSSBrTrq=999.9_ReKi
         Moment=(/-2500000.0_ReKi, 33333.0_ReKi, -111.0_ReKi/)
         HubX=(/0.7071068_ReKi, -0.7071068_ReKi, 0.0_ReKi/); J_DT=1234567.0_ReKi
      case (5)
         GBoxRatio=119.0_ReKi; GenTrq=50000.5_ReKi; HSSBrTrq=10000.0_ReKi
         Moment=(/8500000.0_ReKi, 0.0_ReKi, 0.0_ReKi/)
         HubX=(/0.99619_ReKi, 0.0_ReKi, 0.08716_ReKi/); J_DT=88000000.0_ReKi
      case (6)
         GBoxRatio=1.0_ReKi; GenTrq=0.0_ReKi; HSSBrTrq=0.0_ReKi
         Moment=(/0.0_ReKi, 0.0_ReKi, 0.0_ReKi/)
         HubX=(/1.0_ReKi, 0.0_ReKi, 0.0_ReKi/); J_DT=1.0_ReKi
      case (7)
         GBoxRatio=33.33_ReKi; GenTrq=-1500.25_ReKi; HSSBrTrq=-200.5_ReKi
         Moment=(/123456.789_ReKi, -987654.321_ReKi, 555.5_ReKi/)
         HubX=(/0.26726_ReKi, 0.53452_ReKi, 0.80178_ReKi/); J_DT=77777.7_ReKi
      end select

      accF = rotoraccel_ref(GBoxRatio, GenTrq, HSSBrTrq, Moment, HubX, J_DT)
      accC = adk_sed_rotoraccel(GBoxRatio, GenTrq, HSSBrTrq, Moment, HubX, J_DT)

      b = bitdiff(accF, accC)
      if (b > maxbits) maxbits = b
      ntest = ntest + 1
   end do

   print '(A,I0,A,I0,A)', "SED rotor accel  max ULP bit-diff = ", maxbits, "  (", ntest, " values)"
   if (maxbits == 0) then
      print '(A)', "RESULT: BIT-IDENTICAL"
   else
      print '(A)', "RESULT: MISMATCH"
   end if

contains

   integer(8) function bitdiff(a, b)
      real(ReKi), intent(in) :: a, b
      integer(8) :: ia, ib
      ia = transfer(a, ia)
      ib = transfer(b, ib)
      bitdiff = abs(ia - ib)
   end function

   ! Reference: verbatim core of SED_CalcContStateDeriv (GenDOF true branch)
   real(ReKi) function rotoraccel_ref(GBoxRatio, GenTrq, HSSBrTrq, Moment, HubX, J_DT)
      real(ReKi), intent(in) :: GBoxRatio, GenTrq, HSSBrTrq, Moment(3), HubX(3), J_DT
      real(ReKi) :: GenTrqLSS, BrkTrqLSS, AeroTrq
      GenTrqLSS = GBoxRatio * GenTrq
      BrkTrqLSS = GBoxRatio * HSSBrTrq
      AeroTrq = dot_product(Moment(:), HubX(1:3))
      rotoraccel_ref = real((AeroTrq - GenTrqLSS - BrkTrqLSS)/J_DT, ReKi)
   end function

end program sed_rotordyn_test
