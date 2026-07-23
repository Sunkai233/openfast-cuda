! uniform_test.f90 — 对照: InflowWind UniformField_GetVel(均匀风速) Fortran vs C++。
program uniform_test
  use iso_c_binding
  implicit none
  integer,parameter :: ReKi=c_double
  interface
    subroutine adk_uniform_getvel(RefHeight,RefLength,VelH,ShrV,ShrH,LinShrV,VelGust,VelV, &
       CosAngleV,SinAngleV,CosAngleH,SinAngleH,Position,Velocity) bind(C,name='adk_uniform_getvel')
      use iso_c_binding
      real(c_double),value :: RefHeight,RefLength,VelH,ShrV,ShrH,LinShrV,VelGust,VelV,CosAngleV,SinAngleV,CosAngleH,SinAngleH
      real(c_double) :: Position(*),Velocity(*)
    end subroutine
  end interface
  real(ReKi) :: RefHeight,RefLength,VelH,ShrV,ShrH,LinShrV,VelGust,VelV
  real(ReKi) :: CosAngleV,SinAngleV,CosAngleH,SinAngleH,Position(3)
  real(ReKi) :: vF(3),vC(3),maxd, angH,angV
  integer :: i
  RefHeight=90.0_ReKi; RefLength=125.0_ReKi; VelH=12.0_ReKi; ShrV=0.14_ReKi
  ShrH=0.02_ReKi; LinShrV=0.01_ReKi; VelGust=0.5_ReKi; VelV=0.3_ReKi
  angH=0.15_ReKi; angV=0.05_ReKi
  CosAngleH=cos(angH); SinAngleH=sin(angH); CosAngleV=cos(angV); SinAngleV=sin(angV)
  maxd=0.0_ReKi
  do i=1,5
    Position=(/ 5.0_ReKi*i, -3.0_ReKi*i, 70.0_ReKi+8.0_ReKi*i /)
    call Uniform_F(RefHeight,RefLength,VelH,ShrV,ShrH,LinShrV,VelGust,VelV, &
                   CosAngleV,SinAngleV,CosAngleH,SinAngleH,Position, vF)
    call adk_uniform_getvel(RefHeight,RefLength,VelH,ShrV,ShrH,LinShrV,VelGust,VelV, &
                   CosAngleV,SinAngleV,CosAngleH,SinAngleH,Position, vC)
    maxd=max(maxd, abs(vF(1)-vC(1)), abs(vF(2)-vC(2)), abs(vF(3)-vC(3)))
    print '(A,I1,A,3F12.6)','z=',i,' Vel=',vF
  end do
  print '(A,ES11.2)','InflowWind UniformField_GetVel(均匀风速) 最大逐位差 = ',maxd
  if(maxd==0.0_ReKi) print '(A)','*** InflowWind 均匀风速(幂律+剪切+风向) C++ 逐位复现 bit-identical ***'
contains
  subroutine Uniform_F(RefHeight,RefLength,VelH,ShrV,ShrH,LinShrV,VelGust,VelV, &
       CosAngleV,SinAngleV,CosAngleH,SinAngleH,Position, Velocity)
    real(ReKi),intent(in)::RefHeight,RefLength,VelH,ShrV,ShrH,LinShrV,VelGust,VelV
    real(ReKi),intent(in)::CosAngleV,SinAngleV,CosAngleH,SinAngleH,Position(3)
    real(ReKi),intent(out)::Velocity(3)
    real(ReKi)::V1,V1_rotate,VZ_rotate
    V1=VelH*((Position(3)/RefHeight)**ShrV &
             +(ShrH*(Position(2)*CosAngleH+Position(1)*SinAngleH) &
               +LinShrV*(Position(3)-RefHeight))/RefLength) &
       +VelGust
    V1_rotate=CosAngleV*V1-SinAngleV*VelV
    VZ_rotate=SinAngleV*V1+CosAngleV*VelV
    Velocity=(/V1_rotate*CosAngleH, -V1_rotate*SinAngleH, VZ_rotate/)
  end subroutine
end program
