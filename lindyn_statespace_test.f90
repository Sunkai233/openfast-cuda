! lindyn_statespace_test.f90
! Bit-identical test for LinDyn dxdt = matmul(AA,q) + matmul(BB,Fext) + deactivate DOFs.
! Build: gfortran -O2 -ffp-contract=off -fdefault-real-8 lindyn_statespace_test.f90 adk_lindyn_statespace.o -o test -lstdc++
program lindyn_statespace_test
   implicit none
   integer, parameter :: ReKi = kind(1.0)   ! 8-byte under -fdefault-real-8

   interface
      subroutine adk_lindyn_dxdt(AA, xq, BB, Fext, nx, activeDOFs, dxdt) bind(C,name="adk_lindyn_dxdt")
         use, intrinsic :: iso_c_binding
         real(c_double) :: AA(*), xq(*), BB(*), Fext(*), dxdt(*)
         integer(c_int), value :: nx
         integer(c_int) :: activeDOFs(*)
      end subroutine
   end interface

   integer :: t, i, nx, nq, seed
   integer(8) :: maxbits, b
   real(ReKi), allocatable :: AA(:,:), BB(:,:), xq(:), Fext(:), dxF(:), dxC(:)
   integer, allocatable :: active(:)
   integer :: ntest

   maxbits = 0
   ntest = 0

   do t = 1, 5
      select case (t)
      case (1); nx = 1
      case (2); nx = 2
      case (3); nx = 3
      case (4); nx = 4
      case (5); nx = 6
      end select
      nq = 2*nx
      allocate(AA(nq,nq), BB(nq,nx), xq(nq), Fext(nx), dxF(nq), dxC(nq), active(nx))

      ! Fill with deterministic pseudo-random doubles
      seed = t*100 + 7
      do i = 1, nq*nq
         AA(mod(i-1,nq)+1, (i-1)/nq+1) = prnd(seed)
      end do
      do i = 1, nq*nx
         BB(mod(i-1,nq)+1, (i-1)/nq+1) = prnd(seed)
      end do
      do i = 1, nq
         xq(i) = prnd(seed)
      end do
      do i = 1, nx
         Fext(i) = prnd(seed)
      end do
      ! Active DOF pattern: deactivate every 3rd DOF
      do i = 1, nx
         if (mod(i,3) == 0) then
            active(i) = 0
         else
            active(i) = 1
         end if
      end do

      ! Reference
      call dxdt_ref(AA, xq, BB, Fext, nx, active, dxF)
      ! C++
      dxC = 0.0_ReKi
      call adk_lindyn_dxdt(AA, xq, BB, Fext, nx, active, dxC)

      do i = 1, nq
         b = bitdiff(dxF(i), dxC(i))
         if (b > maxbits) maxbits = b
         ntest = ntest + 1
      end do

      deallocate(AA, BB, xq, Fext, dxF, dxC, active)
   end do

   print '(A,I0,A,I0,A)', "LinDyn dxdt=Ax+Bu  max ULP bit-diff = ", maxbits, "  (", ntest, " values)"
   if (maxbits == 0) then
      print '(A)', "RESULT: BIT-IDENTICAL"
   else
      print '(A)', "RESULT: MISMATCH"
   end if

contains

   real(ReKi) function prnd(s)
      integer, intent(inout) :: s
      s = mod(s*1103515245 + 12345, 2147483647)
      prnd = (real(s,ReKi)/2147483647.0_ReKi) * 2.0_ReKi - 1.0_ReKi
   end function

   integer(8) function bitdiff(a, b)
      real(ReKi), intent(in) :: a, b
      integer(8) :: ia, ib
      ia = transfer(a, ia)
      ib = transfer(b, ib)
      bitdiff = abs(ia - ib)
   end function

   ! Reference: verbatim core of LD_CalcContStateDeriv
   subroutine dxdt_ref(AA, xq, BB, Fext, nx, activeDOFs, dxq)
      real(ReKi), intent(in) :: AA(:,:), xq(:), BB(:,:), Fext(:)
      integer, intent(in) :: nx, activeDOFs(:)
      real(ReKi), intent(out) :: dxq(:)
      integer :: iDOF
      dxq = matmul(AA, xq) + matmul(BB, Fext)
      do iDOF = 1, nx
         if (activeDOFs(iDOF) == 0) then
            dxq(iDOF)    = 0.0_ReKi
            dxq(iDOF+nx) = 0.0_ReKi
         end if
      end do
   end subroutine

end program lindyn_statespace_test
