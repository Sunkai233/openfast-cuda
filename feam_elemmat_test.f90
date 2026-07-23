! feam_elemmat_test.f90
! Bit-identical test for FEAMooring element shape-function Gauss integration.
! Build: gfortran -O2 -ffp-contract=off -fdefault-real-8 feam_elemmat_test.f90 adk_feam_elemmat.o -o test -lstdc++
program feam_elemmat_test
   implicit none
   integer, parameter :: ReKi = kind(1.0)

   interface
      subroutine adk_feam_elemmat(AM, PM, SBEND, STEN, RMASS, RADDM, PMPN, PPA) &
                 bind(C,name="adk_feam_elemmat")
         use, intrinsic :: iso_c_binding
         real(c_double) :: AM(*), PM(*), SBEND(*), STEN(*), RMASS(*), RADDM(*), PMPN(*), PPA(*)
      end subroutine
   end interface

   ! Fortran reference arrays (same shapes as in FEAM.f90)
   real(ReKi) :: AMf(4), PMf(3)
   real(ReKi) :: SBENDf(4,4), STENf(3,4,4), RMASSf(4,4)
   real(ReKi) :: RADDMf(4,4,4,4), PMPNf(3,3), PPAf(3,3,4)
   ! C++ result arrays (flat, matching adk index convention)
   real(ReKi) :: AMc(4), PMc(3)
   real(ReKi) :: SBENDc(16), STENc(48), RMASSc(16)
   real(ReKi) :: RADDMc(256), PMPNc(9), PPAc(36)

   integer(8) :: maxbits, b
   integer :: ntest
   integer :: I,L,M,K

   maxbits = 0; ntest = 0

   call feam_ref(AMf, PMf, SBENDf, STENf, RMASSf, RADDMf, PMPNf, PPAf)

   AMc=0; PMc=0; SBENDc=0; STENc=0; RMASSc=0; RADDMc=0; PMPNc=0; PPAc=0
   call adk_feam_elemmat(AMc, PMc, SBENDc, STENc, RMASSc, RADDMc, PMPNc, PPAc)

   ! Compare. C index for X(I,L) [Fortran I,L 1-based] is ((I-1)*4 + (L-1)) for 4x4.
   do I=1,4
      call cmp(AMf(I), AMc(I), maxbits, ntest)
      do L=1,4
         call cmp(SBENDf(I,L), SBENDc((I-1)*4 + L), maxbits, ntest)
         call cmp(RMASSf(I,L), RMASSc((I-1)*4 + L), maxbits, ntest)
         do M=1,3
            ! STEN(m,I,L): C index ((m-1)*4 + (I-1))*4 + (L-1)
            call cmp(STENf(M,I,L), STENc(((M-1)*4 + (I-1))*4 + L), maxbits, ntest)
         end do
         do M=1,4
            do K=1,4
               ! RADDM(I,L,M,K): C index (((I-1)*4+(L-1))*4+(M-1))*4+(K-1)
               call cmp(RADDMf(I,L,M,K), RADDMc((((I-1)*4+(L-1))*4+(M-1))*4 + K), maxbits, ntest)
            end do
         end do
      end do
   end do
   do I=1,3
      call cmp(PMf(I), PMc(I), maxbits, ntest)
      do L=1,3
         call cmp(PMPNf(I,L), PMPNc((I-1)*3 + L), maxbits, ntest)
         do K=1,4
            ! PPA(I,L,K): C index ((I-1)*3+(L-1))*4 + (K-1)
            call cmp(PPAf(I,L,K), PPAc(((I-1)*3+(L-1))*4 + K), maxbits, ntest)
         end do
      end do
   end do

   print '(A,I0,A,I0,A)', "FEAMooring element Gauss-integ  max ULP bit-diff = ", maxbits, "  (", ntest, " values)"
   if (maxbits == 0) then
      print '(A)', "RESULT: BIT-IDENTICAL"
   else
      print '(A)', "RESULT: MISMATCH"
   end if

contains

   subroutine cmp(a, b, mb, nt)
      real(ReKi), intent(in) :: a, b
      integer(8), intent(inout) :: mb
      integer, intent(inout) :: nt
      integer(8) :: ia, ib, d
      ia = transfer(a, ia)
      ib = transfer(b, ib)
      d = abs(ia - ib)
      if (d > mb) mb = d
      nt = nt + 1
   end subroutine

   ! Reference: verbatim Gauss integration from SetPrimaryParameters
   subroutine feam_ref(AM, PM, SBEND, STEN, RMASS, RADDM, PMPN, PPA)
      real(ReKi), intent(out) :: AM(4), PM(3), SBEND(4,4), STEN(3,4,4), RMASS(4,4)
      real(ReKi), intent(out) :: RADDM(4,4,4,4), PMPN(3,3), PPA(3,3,4)
      real(ReKi) :: GPS(6), GAUSSW(6), SHAP(6,4), SHAPS(6,4), SHAPSS(6,4), PS(6,3)
      real(ReKi) :: W, S, SS, SSS
      integer :: NGAUSS, N, I, L, M, K

      NGAUSS = 6
      GPS(4) =     0.238619186083197
      GPS(5) =     0.661209386466265
      GPS(6) =     0.932469514203152
      GAUSSW(4) = 0.467913934572691
      GAUSSW(5) = 0.360761573048139
      GAUSSW(6) = 0.171324492379170
      GPS(1) = -GPS(6)
      GPS(2) = -GPS(5)
      GPS(3) = -GPS(4)
      GAUSSW(1) = GAUSSW(6)
      GAUSSW(2) = GAUSSW(5)
      GAUSSW(3) = GAUSSW(4)
      do I = 1,NGAUSS
         GPS(I) = (GPS(I) + 1.)/2.
         GAUSSW(I) = GAUSSW(I)/2.
      enddo

      do N=1,NGAUSS
         S = GPS(N)
         SS = S*S
         SSS = S*SS
         SHAP(N,1)   = 1. - 3.*SS + 2.*SSS
         SHAPS(N,1)  =    - 6.*S  + 6.*SS
         SHAPSS(N,1) =    - 6.    + 12.*S
         SHAP(N,2)   = S  - 2.*SS + SSS
         SHAPS(N,2)  = 1. - 4.*S  + 3.*SS
         SHAPSS(N,2) =    - 4.    + 6.*S
         SHAP(N,3)   = 3.*SS - 2.*SSS
         SHAPS(N,3)  = 6.*S  - 6.*SS
         SHAPSS(N,3) = 6.    - 12.*S
         SHAP(N,4)   = -SS   + SSS
         SHAPS(N,4)  = -2.*S + 3.*SS
         SHAPSS(N,4) = -2.   + 6.*S
         PS(N,1) = 1. - 3.*S + 2.*SS
         PS(N,2) = 4.*S - 4.*SS
         PS(N,3) = 2.*SS - S
      enddo

      do I = 1,4
         AM(I) = 0.
         do L = 1,4
            SBEND(I,L)  = 0.
            STEN(1,I,L) = 0.
            STEN(2,I,L) = 0.
            STEN(3,I,L) = 0.
            RMASS(I,L)  = 0.
            do M = 1,4
               do K = 1,4
                  RADDM(I,L,M,K) = 0.
               enddo
            enddo
         enddo
      enddo
      do I=1,3
         PM(I) = 0.
         do L = 1,3
            PMPN(I,L) = 0.
            do K = 1,4
               PPA(I,L,K) = 0.
            enddo
         enddo
      enddo

      do N = 1,NGAUSS
         W = GAUSSW(N)
         do I = 1,4
            AM(I)=AM(I)+SHAP(N,I)*W
            do L = 1,4
               SBEND(I,L)  = SBEND(I,L) +  SHAPSS(N,I)*SHAPSS(N,L)*W
               STEN(1,I,L) = STEN(1,I,L) + PS(N,1)*SHAPS(N,I)*SHAPS(N,L)*W
               STEN(2,I,L) = STEN(2,I,L) + PS(N,2)*SHAPS(N,I)*SHAPS(N,L)*W
               STEN(3,I,L) = STEN(3,I,L) + PS(N,3)*SHAPS(N,I)*SHAPS(N,L)*W
               RMASS(I,L)  = RMASS(I,L) + SHAP(N,I)*SHAP(N,L)*W
               do M = 1,4
                  do K = 1,4
                     RADDM(I,L,M,K) = RADDM(I,L,M,K) + SHAPS(N,I)*SHAPS(N,L)*SHAP(N,M)*SHAP(N,K)*W
                  enddo
               enddo
            enddo
         enddo
         do I = 1,3
            PM(I) = PM(I) + PS(N,I)*W
            do L = 1,3
               PMPN(I,L) = PMPN(I,L) + PS(N,I)*PS(N,L)*W
               do K = 1,4
                  PPA(I,L,K) = PPA(I,L,K) + PS(N,I)*PS(N,L)*SHAP(N,K)*W
               enddo
            enddo
         end do
      enddo
   end subroutine

end program feam_elemmat_test
