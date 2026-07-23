// adk_bd_crvextract.cpp — BeamDyn BD_CrvExtractCrv(旋转矩阵 R -> Wiener-Milenkovic 参数 cc)纯 C++ 逐位复现。
// CrvMatrixR 的逆。四元数式: trace/对角最大者选 case, em=sm0+SIGN(2√sm_i,sm0), cc=4/em·sm[1:3]。
// R 列优先 R[i+j*3]=R(i+1,j+1)。maxloc 取第一个最大(严格 > 更新)。-ffp-contract=off。
#include <cmath>
extern "C" void adk_bd_crvextractcrv(const double* R,double* cc){
   double R11=R[0],R21=R[1],R31=R[2],R12=R[3],R22=R[4],R32=R[5],R13=R[6],R23=R[7],R33=R[8];
   double pivot[4]={R11+R22+R33, R11, R22, R33};
   int i=0; double mx=pivot[0];
   for(int k=1;k<4;k++) if(pivot[k]>mx){ mx=pivot[k]; i=k; }   // maxloc(pivot,1)-1 → 0-based
   double sm[4];
   switch(i){
     case 3: sm[0]=R21-R12;        sm[1]=R13+R31;        sm[2]=R23+R32;        sm[3]=1.0-R11-R22+R33; break;
     case 2: sm[0]=R13-R31;        sm[1]=R12+R21;        sm[2]=1.0-R11+R22-R33; sm[3]=R23+R32;        break;
     case 1: sm[0]=R32-R23;        sm[1]=1.0+R11-R22-R33; sm[2]=R12+R21;        sm[3]=R13+R31;        break;
     default:sm[0]=1.0+R11+R22+R33; sm[1]=R32-R23;        sm[2]=R13-R31;        sm[3]=R21-R12;        break; // case 0
   }
   double em = sm[0] + copysign(2.0*sqrt(sm[i]), sm[0]);   // SIGN(2√sm_i, sm0)
   em = 4.0/em;
   cc[0]=em*sm[1]; cc[1]=em*sm[2]; cc[2]=em*sm[3];
}
