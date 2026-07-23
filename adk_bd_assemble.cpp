// adk_bd_assemble.cpp — BeamDyn BD_AssembleStiffK/BD_AssembleRHS 全局组装(单元→全局, 节点映射+累加)纯 C++ 逐位复现。
// GlobalK 6×Ng×6×Ng 列优先 [d1+n*6+d2*6*Ng+m*6*Ng*6]; ElemK 6×Ne×6×Ne [d1+i*6+d2*6*Ne+j*6*Ne*6]。temp_id=单元节点偏移。
extern "C" void adk_bd_assemblek(int Ne,int Ng,int temp_id,const double* ElemK,double* GlobalK){
   for(int j=0;j<Ne;j++) for(int d2=0;d2<6;d2++) for(int i=0;i<Ne;i++) for(int d1=0;d1<6;d1++){
      int gi=i+temp_id, gj=j+temp_id;
      GlobalK[d1 + gi*6 + d2*6*Ng + gj*6*Ng*6] += ElemK[d1 + i*6 + d2*6*Ne + j*6*Ne*6];
   }
}
extern "C" void adk_bd_assemblerhs(int Ne,int temp_id,const double* ElemRHS,double* GlobalRHS){
   for(int i=0;i<Ne;i++) for(int d=0;d<6;d++)
      GlobalRHS[d + (i+temp_id)*6] += ElemRHS[d + i*6];
}
