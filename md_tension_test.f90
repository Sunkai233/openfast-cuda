! md_tension_test.f90 — 对照: MoorDyn 缆段张力(集中质量法) Fortran vs C++。
program md_tension_test
  use iso_c_binding
  implicit none
  integer,parameter :: DbKi=c_double
  interface
    subroutine adk_md_tension(r0,r1,rd0,rd1,l,ld,EA,BA,Tvec,MagT,MagTd,lstr) bind(C,name='adk_md_tension')
      use iso_c_binding
      real(c_double) :: r0(*),r1(*),rd0(*),rd1(*),Tvec(*)
      real(c_double),value :: l,ld,EA,BA
      real(c_double) :: MagT,MagTd,lstr
    end subroutine
  end interface
  real(DbKi) :: r0(3),r1(3),rd0(3),rd1(3),l,ld,EA,BA
  real(DbKi) :: TvF(3),MagTF,MagTdF,lstrF, TvC(3),MagTC,MagTdC,lstrC, maxd
  integer :: i,k
  maxd=0.0d0
  l=55.0d0; ld=0.01d0; EA=8.0d8; BA=-1.0d6
  do i=1,5
    r0=(/0.0d0, 0.0d0, -200.0d0/)
    r1=(/12.0d0*i, 8.0d0, -200.0d0+11.0d0*i/)
    rd0=(/0.10d0, 0.0d0, 0.05d0/); rd1=(/0.20d0, -0.10d0, 0.15d0/)
    call Tension_F(r0,r1,rd0,rd1,l,ld,EA,BA, TvF,MagTF,MagTdF,lstrF)
    call adk_md_tension(r0,r1,rd0,rd1,l,ld,EA,BA, TvC,MagTC,MagTdC,lstrC)
    maxd=max(maxd, abs(MagTF-MagTC), abs(MagTdF-MagTdC), abs(lstrF-lstrC))
    do k=1,3; maxd=max(maxd, abs(TvF(k)-TvC(k))); end do
    print '(A,I1,A,ES13.5,A,ES13.5)', 'seg',i,' MagT=',MagTF,' MagTd=',MagTdF
  end do
  print '(A,ES11.2)', 'MoorDyn 缆段张力(MagT/MagTd/Tvec/lstr) 最大逐位差 = ', maxd
  if(maxd==0.0d0) print '(A)', '*** MoorDyn 缆段张力(集中质量法) C++ 逐位复现 bit-identical ***'
contains
  subroutine Tension_F(r0,r1,rd0,rd1,l,ld,EA,BA, Tvec,MagT,MagTd,lstr)
    real(DbKi),intent(in)::r0(3),r1(3),rd0(3),rd1(3),l,ld,EA,BA
    real(DbKi),intent(out)::Tvec(3),MagT,MagTd,lstr
    real(DbKi)::u(3),qs(3),Sum1,lstrd; integer::J
    u=r1-r0
    lstr=sqrt(u(1)*u(1)+u(2)*u(2)+u(3)*u(3))   ! TwoNorm
    qs=u/lstr
    Sum1=0.0d0
    do J=1,3; Sum1=Sum1+(r1(J)-r0(J))*(rd1(J)-rd0(J)); end do
    lstrd=Sum1/lstr
    if(lstr/l>1.0d0) then; MagT=EA*(lstr/l-1.0d0); else; MagT=0.0d0; end if
    MagTd=BA*(lstrd-lstr*ld/l)/l
    Tvec=(MagT+MagTd)*qs
  end subroutine
end program
