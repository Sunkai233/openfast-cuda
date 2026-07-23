// adk_bd_diffmtc.cpp — BeamDyn BD_diffmtc(Legendre 谱元 Lagrange 形函数 Shp + 导数 ShpDer)纯 C++ 逐位复现。
// Bauchau eq 17.1-17.5。Shp/ShpDer 列优先存储: (l,j) = arr[l + j*N], l=节点 0..N-1, j=求积点 0..nqp-1。
// bit-identical: 累乘顺序照搬, eps=sqrt(EPSILON), 编译 -ffp-contract=off 排 FMA。
#include <cmath>
extern "C" void adk_bd_diffmtc(int N,const double* GLL,const double* QPtN,int nqp,double* Shp,double* ShpDer){
   const double eps = sqrt(2.220446049250313e-16);   // SQRT(EPSILON(double))
   for(int i=0;i<N*nqp;i++){ Shp[i]=0.0; ShpDer[i]=0.0; }
   // ---- ShpDer ----
   for(int j=0;j<nqp;j++) for(int l=0;l<N;l++){
      int idx=l+j*N;
      if( fabs(QPtN[j]-1.0)<=eps && l==N-1 )       ShpDer[idx]= (double)(N*(N-1))/4.0;
      else if( fabs(QPtN[j]+1.0)<=eps && l==0 )    ShpDer[idx]=-(double)(N*(N-1))/4.0;
      else if( fabs(QPtN[j]-GLL[l])<=eps )         ShpDer[idx]=0.0;
      else{
         double sd=0.0, den=1.0;
         for(int i=0;i<N;i++){
            if(i!=l) den*=(GLL[l]-GLL[i]);
            double dnum=1.0;
            for(int k=0;k<N;k++){
               if(k!=l && k!=i && i!=l) dnum*=(QPtN[j]-GLL[k]);
               else if(i==l)            dnum=0.0;
            }
            sd+=dnum;
         }
         ShpDer[idx]=sd/den;
      }
   }
   // ---- Shp ----
   for(int j=0;j<nqp;j++) for(int l=0;l<N;l++){
      int idx=l+j*N;
      if( fabs(QPtN[j]-GLL[l])<=eps ) Shp[idx]=1.0;
      else{
         double dnum=1.0, den=1.0;
         for(int k=0;k<N;k++){
            if(k!=l){ den*=(GLL[l]-GLL[k]); dnum*=(QPtN[j]-GLL[k]); }
         }
         Shp[idx]=dnum/den;
      }
   }
}
