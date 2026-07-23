// adk_ed_shp.cpp — ElastoDyn SHP(模态形状函数)的纯 C++ 逐位复现。
// SHP = Σ_{I} ModShpAry(I)·CoefTmp·Fract^(J-Deriv) / FlexL^Deriv,  J=I+1, CoefTmp 随 Deriv 切换。
// bit-identical 关键: 整数幂用平方求幂(匹配 gfortran _gfortran_pow_r8_i4),不能用 std::pow(exp/log 路径)。
#include <cstdint>
// gfortran REAL(8)**INTEGER(4) 的算法: exponentiation by squaring
static double ipow(double x, int n){
    if(n==0) return 1.0;
    if(n<0){ x=1.0/x; n=-n; }
    double r=1.0;
    while(n){ if(n&1) r*=x; n>>=1; if(n) x*=x; }
    return r;
}
// ModShpAry: 模态多项式系数(对应幂次 2..PolyOrd), n=系数个数; Deriv=0/1/2
extern "C" double adk_ed_shp(double Fract, double FlexL, const double* ModShpAry, int n, int Deriv){
    int Swtch[3]={0,0,0}; Swtch[Deriv]=1;
    double SHP=0.0;
    for(int I=1; I<=n; I++){            // Fortran 1-based: I=1..n
        int J=I+1;
        int CoefTmp = Swtch[0] + Swtch[1]*J + Swtch[2]*I*J;
        if( (J==2) && (Deriv==2) ){     // 避免 0^0 的特殊分支
            SHP =       ModShpAry[I-1]*CoefTmp                  / ipow(FlexL,Deriv);
        } else {
            SHP = SHP + ModShpAry[I-1]*CoefTmp*ipow(Fract,J-Deriv) / ipow(FlexL,Deriv);
        }
    }
    return SHP;
}
