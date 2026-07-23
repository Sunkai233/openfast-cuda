! catenary_test.f90 — 对照: MoorDyn Catenary 悬链线(全悬空主分支) Fortran vs C++。
program catenary_test
  use iso_c_binding
  implicit none
  integer,parameter :: DbKi=c_double
  interface
    function adk_catenary(XF,ZF,L,EA,W,CB,Tol,HF,VF,it) bind(C,name='adk_catenary')
      use iso_c_binding
      real(c_double),value :: XF,ZF,L,EA,W,CB,Tol
      real(c_double) :: HF,VF
      integer(c_int) :: it
      integer(c_int) :: adk_catenary
    end function
  end interface
  real(DbKi) :: XF,ZF,L,EA,W,CB,Tol,HFf,VFf,HFc,VFc,maxd
  integer :: i, itc, rc
  EA=8.0d8; W=1000.0d0; CB=-1.0d0; Tol=1.0d-5    ! CB<0 强制全悬空分支
  maxd=0.0d0
  print '(A)', '   XF      ZF       HF(Fortran)     VF(Fortran)     |F-C|'
  do i=1,5
    XF=400.0d0+40.0d0*i; ZF=180.0d0; L=470.0d0+10.0d0*i
    call Catenary_F(XF,ZF,L,EA,W,CB,Tol, HFf,VFf)
    rc=adk_catenary(XF,ZF,L,EA,W,CB,Tol, HFc,VFc,itc)
    maxd=max(maxd, abs(HFf-HFc), abs(VFf-VFc))
    print '(2F8.1,2ES16.7,ES11.2)', XF,ZF,HFf,VFf, max(abs(HFf-HFc),abs(VFf-VFc))
  end do
  print '(A,ES11.2)', 'MoorDyn Catenary 悬链线(HF/VF) 全局最大逐位差 = ', maxd
  if(maxd==0.0d0) print '(A)', '*** MoorDyn Catenary (悬链线牛顿迭代解) C++ 逐位复现 bit-identical ***'
contains
  subroutine Catenary_F(XF,ZF,L,EA,W,CB,Tol, HF,VF)
    real(DbKi),intent(in)::XF,ZF,L,EA,W,CB,Tol
    real(DbKi),intent(out)::HF,VF
    real(DbKi)::XF2,ZF2,Lamda0,WL,LOvrEA,VFMinWL,HFOvrW,VFOvrHF,VFMinWLOvrHF
    real(DbKi)::VFOvrHF2,VFMinWLOvrHF2,S1,S2,EXF,EZF,dXFdHF,dXFdVF,dZFdHF,dZFdVF,DET,dHF,dVF,XFl,ZFl,HFl
    integer::I,MaxIter; logical::FirstIter
    XF2=XF*XF; ZF2=ZF*ZF
    if(L<=sqrt(XF2+ZF2)) then; Lamda0=0.2d0; else; Lamda0=sqrt(3.0d0*((L**2-ZF2)/XF2-1.0d0)); end if
    HF=abs(0.5d0*W*XF/Lamda0); VF=0.5d0*W*(ZF/tanh(Lamda0)+L)
    WL=W*L; LOvrEA=L/EA; MaxIter=int(1.0d0/Tol)
    HFl=max(HF,Tol); XFl=max(XF,Tol); ZFl=max(ZF,Tol); HF=HFl
    I=1; FirstIter=.true.; dHF=0.0d0; dVF=0.0d0
    do
      VFMinWL=VF-WL; HFOvrW=HF/W; VFOvrHF=VF/HF; VFMinWLOvrHF=VFMinWL/HF
      VFOvrHF2=VFOvrHF*VFOvrHF; VFMinWLOvrHF2=VFMinWLOvrHF*VFMinWLOvrHF
      S1=sqrt(1.0d0+VFOvrHF2); S2=sqrt(1.0d0+VFMinWLOvrHF2)
      EXF=(LOG(VFOvrHF+S1)-LOG(VFMinWLOvrHF+S2))*HFOvrW + LOvrEA*HF - XFl
      EZF=(S1-S2)*HFOvrW + LOvrEA*(VF-0.5d0*WL) - ZFl
      dXFdHF=(LOG(VFOvrHF+S1)-LOG(VFMinWLOvrHF+S2))/W &
            -((VFOvrHF+VFOvrHF2/S1)/(VFOvrHF+S1)-(VFMinWLOvrHF+VFMinWLOvrHF2/S2)/(VFMinWLOvrHF+S2))/W + LOvrEA
      dXFdVF=((1.0d0+VFOvrHF/S1)/(VFOvrHF+S1)-(1.0d0+VFMinWLOvrHF/S2)/(VFMinWLOvrHF+S2))/W
      dZFdHF=(S1-S2)/W - (VFOvrHF2/S1-VFMinWLOvrHF2/S2)/W
      dZFdVF=(VFOvrHF/S1-VFMinWLOvrHF/S2)/W + LOvrEA
      DET=dXFdHF*dZFdVF-dXFdVF*dZFdHF
      dHF=(-dZFdVF*EXF+dXFdVF*EZF)/DET; dVF=(dZFdHF*EXF-dXFdHF*EZF)/DET
      dHF=dHF*(1.0d0-Tol*I); dVF=dVF*(1.0d0-Tol*I)
      dHF=max(dHF,(Tol-1.0d0)*HF)
      if((abs(dHF)<=abs(Tol*HF)).and.(abs(dVF)<=abs(Tol*VF))) then; exit
      else if((I==MaxIter).and.FirstIter) then
        XF2=XFl*XFl; ZF2=ZFl*ZFl
        if(L<=sqrt(XF2+ZF2)) then; Lamda0=0.2d0; else; Lamda0=sqrt(3.0d0*((L*L-ZF2)/XF2-1.0d0)); end if
        HF=max(abs(0.5d0*W*XFl/Lamda0),Tol); VF=0.5d0*W*(ZFl/tanh(Lamda0)+L)
        I=0; FirstIter=.false.; dHF=0.0d0; dVF=0.0d0
      else if((I==MaxIter).and.(.not.FirstIter)) then; exit
      end if
      HF=HF+dHF; VF=VF+dVF; I=I+1
    end do
  end subroutine
end program
