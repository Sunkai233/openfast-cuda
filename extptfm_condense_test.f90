! extptfm_condense_test.f90
! Bit-identical test for ExtPtfm SetStateMatrices C/D condensation (matmul blocks).
! Build: gfortran -O2 -ffp-contract=off -fdefault-real-8 extptfm_condense_test.f90 adk_extptfm_condense.o -o test -lstdc++
program extptfm_condense_test
   implicit none
   integer, parameter :: ReKi = kind(1.0)

   interface
      subroutine adk_extptfm_condense(n2, M12, K22, C22, C12, C21, M21, C11, M11, &
                                      CMat_blk1, CMat_blk2, DMat_712, DMat_1318) &
                                      bind(C,name="adk_extptfm_condense")
         use, intrinsic :: iso_c_binding
         integer(c_int), value :: n2
         real(c_double) :: M12(*), K22(*), C22(*), C12(*), C21(*), M21(*), C11(*), M11(*)
         real(c_double) :: CMat_blk1(*), CMat_blk2(*), DMat_712(*), DMat_1318(*)
      end subroutine
   end interface

   integer :: t, n2, i, j, seed
   integer(8) :: maxbits, b
   real(ReKi), allocatable :: M12(:,:), K22(:,:), C22(:,:), C12(:,:), C21(:,:), M21(:,:)
   real(ReKi) :: C11(6,6), M11(6,6)
   real(ReKi), allocatable :: Cb1F(:,:), Cb2F(:,:)
   real(ReKi) :: D712F(6,6), D1318F(6,6)
   real(ReKi), allocatable :: Cb1C(:,:), Cb2C(:,:)
   real(ReKi) :: D712C(6,6), D1318C(6,6)
   integer :: ntest

   maxbits = 0; ntest = 0

   do t = 1, 4
      select case (t)
      case (1); n2 = 1
      case (2); n2 = 2
      case (3); n2 = 4
      case (4); n2 = 8
      end select
      allocate(M12(6,n2), K22(n2,n2), C22(n2,n2), C12(6,n2), C21(n2,6), M21(n2,6))
      allocate(Cb1F(6,n2), Cb2F(6,n2), Cb1C(6,n2), Cb2C(6,n2))

      seed = t*1000 + 13
      do j=1,n2; do i=1,6;  M12(i,j)=prnd(seed); enddo; enddo
      do j=1,n2; do i=1,n2; K22(i,j)=prnd(seed); enddo; enddo
      do j=1,n2; do i=1,n2; C22(i,j)=prnd(seed); enddo; enddo
      do j=1,n2; do i=1,6;  C12(i,j)=prnd(seed); enddo; enddo
      do j=1,6;  do i=1,n2; C21(i,j)=prnd(seed); enddo; enddo
      do j=1,6;  do i=1,n2; M21(i,j)=prnd(seed); enddo; enddo
      do j=1,6;  do i=1,6;  C11(i,j)=prnd(seed); enddo; enddo
      do j=1,6;  do i=1,6;  M11(i,j)=prnd(seed); enddo; enddo

      ! Reference (verbatim from SetStateMatrices)
      Cb1F  = matmul(M12, K22)
      Cb2F  = matmul(M12, C22) - C12
      D712F = -C11 + matmul(M12, C21)
      D1318F= -M11 + matmul(M12, M21)

      ! C++
      Cb1C=0; Cb2C=0; D712C=0; D1318C=0
      call adk_extptfm_condense(n2, M12, K22, C22, C12, C21, M21, C11, M11, &
                                Cb1C, Cb2C, D712C, D1318C)

      call accmax(Cb1F,  Cb1C,  6*n2, maxbits, ntest)
      call accmax(Cb2F,  Cb2C,  6*n2, maxbits, ntest)
      call accmax(D712F, D712C, 36,   maxbits, ntest)
      call accmax(D1318F,D1318C,36,   maxbits, ntest)

      deallocate(M12,K22,C22,C12,C21,M21,Cb1F,Cb2F,Cb1C,Cb2C)
   end do

   print '(A,I0,A,I0,A)', "ExtPtfm C/D condense  max ULP bit-diff = ", maxbits, "  (", ntest, " values)"
   if (maxbits == 0) then
      print '(A)', "RESULT: BIT-IDENTICAL"
   else
      print '(A)', "RESULT: MISMATCH"
   end if

contains

   subroutine accmax(a, b, n, mb, nt)
      real(ReKi), intent(in) :: a(*), b(*)
      integer, intent(in) :: n
      integer(8), intent(inout) :: mb
      integer, intent(inout) :: nt
      integer :: k
      integer(8) :: d, ia, ib
      do k=1,n
         ia = transfer(a(k), ia)
         ib = transfer(b(k), ib)
         d = abs(ia - ib)
         if (d > mb) mb = d
         nt = nt + 1
      end do
   end subroutine

   real(ReKi) function prnd(s)
      integer, intent(inout) :: s
      s = mod(s*1103515245 + 12345, 2147483647)
      prnd = (real(s,ReKi)/2147483647.0_ReKi) * 2.0_ReKi - 1.0_ReKi
   end function

end program extptfm_condense_test
