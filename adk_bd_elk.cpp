// adk_bd_elk.cpp — BeamDyn BD_ElementMatrixGA2 单元刚度矩阵 elk 组装(高斯积分+形函数加权)纯 C++ 逐位复现。
// 雅可比块 Qe/Ki/Pe/Oe/Stif 为 6×6×Q 列优先 [d1+d2*6+q*36]; 权重 Q×N×N 列优先 [q+i*Q+j*Q*N];
// elk 6×N×6×N 列优先 [d1+i*6+d2*6*N+j*6*N*6]。四项积分按原顺序累加, -ffp-contract=off 排 FMA。
extern "C" void adk_bd_elk(int N,int Q,const double* Qe,const double* Ki,const double* Pe,
   const double* Oe,const double* Stif,const double* SSJ,const double* SSD,const double* SDSDJ,double* elk){
   for(int j=0;j<N;j++) for(int d2=0;d2<6;d2++) for(int i=0;i<N;i++) for(int d1=0;d1<6;d1++){
      double e=0.0;
      for(int q=0;q<Q;q++) e += (Qe[d1+d2*6+q*36]+Ki[d1+d2*6+q*36])*SSJ[q+i*Q+j*Q*N];   // (Qe+Ki)·Shp_Shp_Jac
      for(int q=0;q<Q;q++) e +=  Pe[d1+d2*6+q*36]*SSD[q+i*Q+j*Q*N];                       // Pe·Shp_ShpDer(i,j)
      for(int q=0;q<Q;q++) e +=  Oe[d1+d2*6+q*36]*SSD[q+j*Q+i*Q*N];                       // Oe·Shp_ShpDer(j,i)
      for(int q=0;q<Q;q++) e += Stif[d1+d2*6+q*36]*SDSDJ[q+i*Q+j*Q*N];                    // Stif·ShpDer_ShpDer_Jac
      elk[d1+i*6+d2*6*N+j*6*N*6]=e;
   }
}
