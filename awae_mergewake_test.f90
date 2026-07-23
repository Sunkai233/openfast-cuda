! awae_mergewake_test.f90
! Bit-identical test for AWAE mergeWakeVel + mergeWakeWAT_k.
! Build: gfortran -O2 -ffp-contract=off -fdefault-real-8 awae_mergewake_test.f90 adk_awae_mergewake.o -o test -lstdc++
! IMPORTANT: SiKi must be real(4) single precision; ReKi is real(8) (default real under -fdefault-real-8).
program awae_mergewake_test
   implicit none
   integer, parameter :: ReKi = kind(1.0)       ! 8-byte under -fdefault-real-8
   integer, parameter :: SiKi = 4               ! single precision real(4)

   interface
      subroutine adk_merge_wake_vel(n_wake, wk_V, wk_R_p2i, V_qs) bind(C,name="adk_merge_wake_vel")
         use, intrinsic :: iso_c_binding
         integer(c_int), value :: n_wake
         real(c_double) :: wk_V(*), wk_R_p2i(*)
         real(c_float)  :: V_qs(*)
      end subroutine
      function adk_merge_wake_wat_k(n_wake, wk_WAT_k) bind(C,name="adk_merge_wake_wat_k") result(r)
         use, intrinsic :: iso_c_binding
         integer(c_int), value :: n_wake
         real(c_double) :: wk_WAT_k(*)
         real(c_double) :: r
      end function
   end interface

   integer :: t, nw, iw, i, seed
   integer(8) :: maxbits_v, maxbits_k, b
   integer(4) :: ia4, ib4
   integer :: ntest_v, ntest_k
   real(ReKi), allocatable :: wk_V(:,:), wk_R_p2i(:,:,:), wk_WAT_k(:)
   real(SiKi) :: V_qsF(3), V_qsC(3)
   real(ReKi) :: WAT_kF, WAT_kC

   maxbits_v = 0; maxbits_k = 0; ntest_v = 0; ntest_k = 0

   do t = 1, 6
      select case (t)
      case (1); nw = 1
      case (2); nw = 2
      case (3); nw = 3
      case (4); nw = 4
      case (5); nw = 2
      case (6); nw = 5
      end select
      allocate(wk_V(3,nw), wk_R_p2i(3,3,nw), wk_WAT_k(nw))

      seed = t*777 + 3
      do iw = 1, nw
         ! deficit velocities (negative-ish, like real wake deficits)
         wk_V(1,iw) = -2.0_ReKi - prnd(seed)
         wk_V(2,iw) =  prnd(seed)*0.5_ReKi
         wk_V(3,iw) =  prnd(seed)*0.5_ReKi
         ! Build a proper rotation matrix from a small yaw angle so columns are orthonormal
         call yaw_rot(0.1_ReKi*real(iw,ReKi) + 0.05_ReKi*prnd(seed), wk_R_p2i(:,:,iw))
         wk_WAT_k(iw) = 0.3_ReKi + 0.5_ReKi*abs(prnd(seed))
      end do

      ! --- mergeWakeVel ---
      call mergeWakeVel_ref(nw, wk_V, wk_R_p2i, V_qsF)
      V_qsC = 0.0_SiKi
      call adk_merge_wake_vel(nw, wk_V, wk_R_p2i, V_qsC)
      do i = 1, 3
         ia4 = transfer(V_qsF(i), ia4)
         ib4 = transfer(V_qsC(i), ib4)
         b = abs(int(ia4,8) - int(ib4,8))
         if (b > maxbits_v) maxbits_v = b
         ntest_v = ntest_v + 1
      end do

      ! --- mergeWakeWAT_k ---
      call mergeWakeWAT_k_ref(nw, wk_WAT_k, WAT_kF)
      WAT_kC = adk_merge_wake_wat_k(nw, wk_WAT_k)
      b = bitdiff8(WAT_kF, WAT_kC)
      if (b > maxbits_k) maxbits_k = b
      ntest_k = ntest_k + 1

      deallocate(wk_V, wk_R_p2i, wk_WAT_k)
   end do

   print '(A,I0,A,I0,A)', "AWAE mergeWakeVel   max ULP bit-diff = ", maxbits_v, "  (", ntest_v, " single values)"
   print '(A,I0,A,I0,A)', "AWAE mergeWakeWAT_k max ULP bit-diff = ", maxbits_k, "  (", ntest_k, " double values)"
   if (maxbits_v == 0 .and. maxbits_k == 0) then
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

   real(ReKi) function prnd(s)
      integer, intent(inout) :: s
      s = mod(s*1103515245 + 12345, 2147483647)
      prnd = (real(s,ReKi)/2147483647.0_ReKi) * 2.0_ReKi - 1.0_ReKi
   end function

   subroutine yaw_rot(ang, R)
      real(ReKi), intent(in) :: ang
      real(ReKi), intent(out) :: R(3,3)
      real(ReKi) :: c, s
      c = cos(ang); s = sin(ang)
      R(:,1) = (/  c,  s, 0.0_ReKi /)
      R(:,2) = (/ -s,  c, 0.0_ReKi /)
      R(:,3) = (/ 0.0_ReKi, 0.0_ReKi, 1.0_ReKi /)
   end subroutine

   ! Reference: verbatim mergeWakeVel (with else branch of xhatBar normalization)
   subroutine mergeWakeVel_ref(n_wake, wk_V, wk_R_p2i, V_qs)
      integer, intent(in) :: n_wake
      real(ReKi), intent(in) :: wk_V(:,:), wk_R_p2i(:,:,:)
      real(SiKi), intent(out) :: V_qs(3)
      real(ReKi) :: V_wake(3), xhatBar(3), xhatBar_norm, Vx_term
      real(SiKi) :: Vx_sum2, V_sum(3)
      real(ReKi) :: Vax_qs(3), Vtv_qs(3)
      integer :: iw
      xhatBar(:) = 0.0_ReKi
      do iw=1,n_wake
         xhatBar = xhatBar + abs(wk_V(1,iw)) * wk_R_p2i(:,1,iw)
      enddo
      xhatBar_norm = sqrt(xhatBar(1)*xhatBar(1)+ xhatBar(2)*xhatBar(2)+ xhatBar(3)*xhatBar(3))
      ! inputs are non-degenerate => else branch
      xhatBar = xhatBar / xhatBar_norm
      Vx_sum2   = 0.0_ReKi
      V_sum     = 0.0_ReKi
      do iw = 1,n_wake
         V_wake  = wk_V(1,iw) * wk_R_p2i(:,1,iw) + wk_V(2,iw) * wk_R_p2i(:,2,iw) + wk_V(3,iw) * wk_R_p2i(:,3,iw)
         V_sum   = V_sum   + V_wake
         Vx_term = dot_product( xhatBar, V_wake )
         Vx_sum2 = Vx_sum2 + Vx_term*Vx_term
      end do
      Vtv_qs = V_sum - dot_product(V_sum, xhatBar)*xhatBar
      Vax_qs = - xhatBar*sqrt(Vx_sum2)
      V_qs = real(Vax_qs + Vtv_qs, SiKi)
   end subroutine

   ! Reference: verbatim mergeWakeWAT_k
   subroutine mergeWakeWAT_k_ref(n_wake, wk_WAT_k, WAT_k)
      integer, intent(in) :: n_wake
      real(ReKi), intent(in) :: wk_WAT_k(:)
      real(ReKi), intent(out) :: WAT_k
      integer :: iw
      WAT_k = 0.0_ReKi
      do iw = 1,n_wake
         WAT_k = WAT_k + wk_WAT_k(iw)*wk_WAT_k(iw)
      enddo
      WAT_k = sqrt(WAT_k)
   end subroutine

end program awae_mergewake_test
