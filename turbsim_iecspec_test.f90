! turbsim_iecspec_test.f90
! Bit-identical test for Spec_IECKAI and Spec_IECVKM vs C++ kernels.
! Build: gfortran -O2 -ffp-contract=off -fdefault-real-8 turbsim_iecspec_test.f90 adk_turbsim_iecspec.o -o test
! ReKi = double in this build.

program turbsim_iecspec_test
   implicit none
   ! With -fdefault-real-8, default real (kind(1.0)) becomes 8-byte. Do NOT use kind(1.0d0)
   ! because that promotes to REAL(16) under this flag. ReKi = default real kind = 8.
   integer, parameter :: ReKi = kind(1.0)

   interface
      subroutine adk_spec_ieckai(UHub, SigmaIEC, L_k, Freq, NumFreq, Spec) bind(C,name="adk_spec_ieckai")
         use, intrinsic :: iso_c_binding
         real(c_double), value :: UHub
         real(c_double) :: SigmaIEC(*), L_k(*), Freq(*), Spec(*)
         integer(c_int), value :: NumFreq
      end subroutine
      subroutine adk_spec_iecvkm(UHub, SigmaIEC_u, IntegralScale, Freq, NumFreq, Spec) bind(C,name="adk_spec_iecvkm")
         use, intrinsic :: iso_c_binding
         real(c_double), value :: UHub, SigmaIEC_u
         real(c_double) :: IntegralScale(*), Freq(*), Spec(*)
         integer(c_int), value :: NumFreq
      end subroutine
   end interface

   integer, parameter :: NF = 5
   integer :: t, i
   integer(8) :: maxbits_kai, maxbits_vkm, b
   real(ReKi) :: UHub, SigmaIEC(3), L_k(3), Freq(NF), SigmaIEC_u, IntegralScale(3)
   real(ReKi) :: SpecF(NF,3), SpecC(NF,3)

   maxbits_kai = 0
   maxbits_vkm = 0

   ! Frequency array (shared)
   Freq = (/ 0.01_ReKi, 0.05_ReKi, 0.2_ReKi, 1.0_ReKi, 3.7_ReKi /)

   do t = 1, 6
      select case (t)
      case (1)
         UHub = 8.0_ReKi
         SigmaIEC = (/ 1.8_ReKi, 1.44_ReKi, 0.9_ReKi /)
         L_k      = (/ 340.2_ReKi, 113.4_ReKi, 27.72_ReKi /)
         SigmaIEC_u = 1.8_ReKi
         IntegralScale = (/ 73.5_ReKi, 73.5_ReKi, 73.5_ReKi /)
      case (2)
         UHub = 11.4_ReKi
         SigmaIEC = (/ 2.512_ReKi, 2.0096_ReKi, 1.256_ReKi /)
         L_k      = (/ 340.2_ReKi, 113.4_ReKi, 27.72_ReKi /)
         SigmaIEC_u = 2.512_ReKi
         IntegralScale = (/ 73.5_ReKi, 73.5_ReKi, 73.5_ReKi /)
      case (3)
         UHub = 25.0_ReKi
         SigmaIEC = (/ 3.91_ReKi, 3.128_ReKi, 1.955_ReKi /)
         L_k      = (/ 340.2_ReKi, 113.4_ReKi, 27.72_ReKi /)
         SigmaIEC_u = 3.91_ReKi
         IntegralScale = (/ 170.0_ReKi, 170.0_ReKi, 170.0_ReKi /)
      case (4)
         UHub = 3.2_ReKi
         SigmaIEC = (/ 0.704_ReKi, 0.5632_ReKi, 0.352_ReKi /)
         L_k      = (/ 42.0_ReKi, 14.0_ReKi, 3.42_ReKi /)
         SigmaIEC_u = 0.704_ReKi
         IntegralScale = (/ 21.0_ReKi, 21.0_ReKi, 21.0_ReKi /)
      case (5)
         UHub = 15.0_ReKi
         SigmaIEC = (/ 2.1_ReKi, 1.68_ReKi, 1.05_ReKi /)
         L_k      = (/ 280.0_ReKi, 93.33_ReKi, 22.82_ReKi /)
         SigmaIEC_u = 2.1_ReKi
         IntegralScale = (/ 120.0_ReKi, 120.0_ReKi, 120.0_ReKi /)
      case (6)
         UHub = 50.0_ReKi
         SigmaIEC = (/ 5.5_ReKi, 4.4_ReKi, 2.75_ReKi /)
         L_k      = (/ 500.0_ReKi, 166.7_ReKi, 40.75_ReKi /)
         SigmaIEC_u = 5.5_ReKi
         IntegralScale = (/ 250.0_ReKi, 250.0_ReKi, 250.0_ReKi /)
      end select

      ! ---- Kaimal ----
      call Spec_IECKAI_ref(UHub, SigmaIEC, L_k, Freq, NF, SpecF)
      SpecC = 0.0_ReKi
      call adk_spec_ieckai(UHub, SigmaIEC, L_k, Freq, NF, SpecC)
      do i = 1, NF*3
         b = bitdiff(reshape(SpecF,(/NF*3/)), reshape(SpecC,(/NF*3/)), i)
         if (b > maxbits_kai) maxbits_kai = b
      end do

      ! ---- von Karman ----
      call Spec_IECVKM_ref(UHub, SigmaIEC_u, IntegralScale, Freq, NF, SpecF)
      SpecC = 0.0_ReKi
      call adk_spec_iecvkm(UHub, SigmaIEC_u, IntegralScale, Freq, NF, SpecC)
      do i = 1, NF*3
         b = bitdiff(reshape(SpecF,(/NF*3/)), reshape(SpecC,(/NF*3/)), i)
         if (b > maxbits_vkm) maxbits_vkm = b
      end do
   end do

   print '(A,I0)', "TurbSim Spec_IECKAI  max ULP bit-diff = ", maxbits_kai
   print '(A,I0)', "TurbSim Spec_IECVKM  max ULP bit-diff = ", maxbits_vkm
   if (maxbits_kai == 0 .and. maxbits_vkm == 0) then
      print '(A)', "RESULT: BIT-IDENTICAL (6 test sets x 15 values each)"
   else
      print '(A)', "RESULT: MISMATCH"
   end if

contains

   integer(8) function bitdiff(a, b, idx)
      real(ReKi), intent(in) :: a(:), b(:)
      integer, intent(in) :: idx
      integer(8) :: ia, ib
      ia = transfer(a(idx), ia)
      ib = transfer(b(idx), ib)
      bitdiff = abs(ia - ib)
   end function

   ! ---- Reference copies of the Fortran subroutines (verbatim from VelocitySpectra.f90) ----
   subroutine Spec_IECKAI_ref(UHub, SigmaIEC, L_k, Freq, NumFreq, Spec)
      integer, intent(in) :: NumFreq
      real(ReKi), intent(in) :: SigmaIEC(3), L_k(3), UHub, Freq(NumFreq)
      real(ReKi), intent(inout) :: Spec(NumFreq,3)
      real(ReKi), parameter :: Exp1 = 5.0/3.0
      real(ReKi) :: L_over_U(3), SigmaLU(3)
      integer :: I, IVec
      L_over_U = L_k / UHub
      SigmaLU  = 4.0 * SigmaIEC**2 * L_over_U
      do IVec = 1,3
         L_over_U(IVec) = 6.0*L_over_U(IVec)
         do I = 1,NumFreq
            Spec(I,IVec) = SigmaLU(IVec) / ( 1.0 + L_over_U(IVec)*Freq(I) )**Exp1
         enddo
      enddo
   end subroutine

   subroutine Spec_IECVKM_ref(UHub, SigmaIEC_u, IntegralScale, Freq, NumFreq, Spec)
      integer, intent(in) :: NumFreq
      real(ReKi), intent(in) :: SigmaIEC_u, IntegralScale(3), UHub, Freq(NumFreq)
      real(ReKi), intent(out) :: Spec(NumFreq,3)
      real(ReKi), parameter :: Exp1 =  5.0/6.0
      real(ReKi), parameter :: Exp2 = 11.0/6.0
      real(ReKi) :: FLU2, L1_U, SigmaL1_U, Tmp
      integer :: I
      L1_U   = IntegralScale(1)/UHub
      SigmaL1_U = 2.0*SigmaIEC_u*SigmaIEC_u*L1_U
      do I=1,NumFreq
         FLU2      = ( Freq(I)*L1_U )**2
         Tmp       = 1.0 + 71.0*FLU2
         Spec(I,1) = 2.0*SigmaL1_U/Tmp**Exp1
         Spec(I,2) = SigmaL1_U*( 1.0 + 189.0*FLU2 )/Tmp**Exp2
         Spec(I,3) = Spec(I,2)
      enddo
   end subroutine

end program turbsim_iecspec_test
