// adk_ed_rfurl.cpp — ElastoDyn RFurling(转子furl力矩, RFrlMod=1)纯 C++ 逐位复现。
// 线性弹簧 + 双向弹簧停止(上/下) + 线性阻尼 + 双向阻尼停止。纯算术+区间比较,bit-identical 靠运算顺序一致。
extern "C" double adk_ed_rfurl(double RFrlDef,double RFrlRate,
   double RFrlSpr,double RFrlUSSP,double RFrlUSSpr,double RFrlDSSP,double RFrlDSSpr,
   double RFrlDmp,double RFrlUSDP,double RFrlUSDmp,double RFrlDSDP,double RFrlDSDmp){
   // 线性弹簧 + 弹簧停止
   double RFrlSMom = -RFrlSpr*RFrlDef;
   if( RFrlDef > RFrlUSSP ){        RFrlSMom = RFrlSMom - RFrlUSSpr*( RFrlDef - RFrlUSSP ); }
   else if( RFrlDef < RFrlDSSP ){   RFrlSMom = RFrlSMom - RFrlDSSpr*( RFrlDef - RFrlDSSP ); }
   // 线性阻尼 + 阻尼停止
   double RFrlDMom = -RFrlDmp*RFrlRate;
   if( RFrlDef > RFrlUSDP ){        RFrlDMom = RFrlDMom - RFrlUSDmp*RFrlRate; }
   else if( RFrlDef < RFrlDSDP ){   RFrlDMom = RFrlDMom - RFrlDSDmp*RFrlRate; }
   return RFrlSMom + RFrlDMom;
}
