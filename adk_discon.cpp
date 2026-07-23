// adk_discon.cpp — NREL 5MW 控制器 DISCON 的纯 C++ 逐位复现(Bladed-style 控制器 DLL)。
// 编成 libdiscon_adk.so 替换 Fortran DISCON.so,跑完整 OpenFAST 仿真对比时序。
// 单精度(对应 Fortran REAL(4))。控制律:转速低通滤波 + 五分区变速扭矩 + 增益调度变桨 PI + 速率限制。
// 索引: Fortran avrSWAP(N) == C avrSWAP[N-1]。
#include <cmath>
#include <cstdio>
#include <cstdlib>

// ===== NREL 5MW 控制器常量(单精度,与 DISCON.F90 PARAMETER 一致)=====
static const float CornerFreq = 1.570796f;
static const float OnePlusEps = 1.0f + 1.1920929e-7f;          // 1 + EPSILON(single)
static const float PC_DT=0.000125f, PC_KI=0.008068634f, PC_KK=0.1099965f, PC_KP=0.01882681f;
static const float PC_MaxPit=1.570796f, PC_MaxRat=0.1396263f, PC_MinPit=0.0f, PC_RefSpd=122.9096f;
static const float VS_DT=0.000125f, VS_CtInSp=70.16224f, VS_MaxRat=15000.0f, VS_MaxTq=47402.91f;
static const float VS_Rgn2K=2.332287f, VS_Rgn2Sp=91.21091f, VS_Rgn3MP=0.01745329f;
static const float VS_RtGnSp=121.6805f, VS_RtPwr=5296610.0f, VS_SlPc=10.0f;

// ===== SAVE 状态(对应 Fortran SAVE 变量)=====
static float GenSpeedF, IntSpdErr, LastGenTrq, PitCom[3]={0,0,0};
static float LastTime, LastTimePC, LastTimeVS;
static float VS_SySp, VS_Slope15, VS_Slope25, VS_TrGnSp;
static int   g_dump=-1; static FILE* g_fp=nullptr;

extern "C" void DISCON(float* avrSWAP, int* aviFAIL, char* /*accINFILE*/, char* /*avcOUTNAME*/, char* /*avcMSG*/){
    int   iStatus  = (int)lroundf(avrSWAP[0]);   // (1)
    int   NumBl    = (int)lroundf(avrSWAP[60]);  // (61)
    float BlPitch[3] = { avrSWAP[3], avrSWAP[32], avrSWAP[33] }; // (4)(33)(34)
    float GenSpeed = avrSWAP[19];                 // (20)
    float Time     = avrSWAP[1];                  // (2)
    *aviFAIL = 0;
    if(g_dump<0){ const char*e=getenv("ADK_DISCON_DUMP"); g_dump=(e&&e[0]=='1')?1:0;
        if(g_dump) g_fp=fopen("discon_adk_dump.txt","w"); }

    // ---- 初始化(第一次调用)----
    if(iStatus==0){
        VS_SySp    = VS_RtGnSp/(1.0f + 0.01f*VS_SlPc);
        VS_Slope15 = (VS_Rgn2K*VS_Rgn2Sp*VS_Rgn2Sp)/(VS_Rgn2Sp - VS_CtInSp);
        VS_Slope25 = (VS_RtPwr/VS_RtGnSp)/(VS_RtGnSp - VS_SySp);
        if(VS_Rgn2K==0.0f) VS_TrGnSp = VS_SySp;
        else VS_TrGnSp = (VS_Slope25 - sqrtf(VS_Slope25*(VS_Slope25 - 4.0f*VS_Rgn2K*VS_SySp)))/(2.0f*VS_Rgn2K);
        GenSpeedF = GenSpeed;
        for(int k=0;k<3;k++) PitCom[k]=BlPitch[k];
        float GK = 1.0f/(1.0f + PitCom[0]/PC_KK);
        IntSpdErr = PitCom[0]/(GK*PC_KI);
        LastTime = Time; LastTimePC = Time - PC_DT; LastTimeVS = Time - VS_DT;
    }

    if(iStatus>=0 && *aviFAIL>=0){
        // 输出标志位清零(与 Fortran 一致)
        avrSWAP[35]=0; avrSWAP[40]=0; avrSWAP[45]=0; avrSWAP[47]=0; avrSWAP[64]=0;
        avrSWAP[71]=0; avrSWAP[78]=0; avrSWAP[79]=0; avrSWAP[80]=0;

        // (1) 转速低通滤波(单极点递归)
        float Alpha = expf((LastTime - Time)*CornerFreq);
        GenSpeedF = (1.0f - Alpha)*GenSpeed + Alpha*GenSpeedF;

        // (2) 变速扭矩控制(五分区)
        float ElapTime = Time - LastTimeVS;
        if((Time*OnePlusEps - LastTimeVS) >= VS_DT){
            float GenTrq;
            if(GenSpeedF >= VS_RtGnSp || PitCom[0] >= VS_Rgn3MP) GenTrq = VS_RtPwr/GenSpeedF;     // region 3
            else if(GenSpeedF <= VS_CtInSp)                      GenTrq = 0.0f;                    // region 1
            else if(GenSpeedF <  VS_Rgn2Sp)                      GenTrq = VS_Slope15*(GenSpeedF - VS_CtInSp); // 1.5
            else if(GenSpeedF <  VS_TrGnSp)                      GenTrq = VS_Rgn2K*GenSpeedF*GenSpeedF;       // 2
            else                                                 GenTrq = VS_Slope25*(GenSpeedF - VS_SySp);   // 2.5
            GenTrq = fminf(GenTrq, VS_MaxTq);
            if(iStatus==0) LastGenTrq = GenTrq;
            float TrqRate = (GenTrq - LastGenTrq)/ElapTime;
            TrqRate = fminf(fmaxf(TrqRate, -VS_MaxRat), VS_MaxRat);
            GenTrq = LastGenTrq + TrqRate*ElapTime;
            LastTimeVS = Time; LastGenTrq = GenTrq;
        }
        avrSWAP[34]=1; avrSWAP[55]=0; avrSWAP[46]=LastGenTrq;   // (35)(56)(47)

        // (3) 增益调度变桨 PI 控制
        float PitComP=0,PitComI=0,PitComT=0,SpdErr=0; ElapTime = Time - LastTimePC;
        if((Time*OnePlusEps - LastTimePC) >= PC_DT){
            float GK = 1.0f/(1.0f + PitCom[0]/PC_KK);
            SpdErr = GenSpeedF - PC_RefSpd;
            IntSpdErr = IntSpdErr + SpdErr*ElapTime;
            IntSpdErr = fminf(fmaxf(IntSpdErr, PC_MinPit/(GK*PC_KI)), PC_MaxPit/(GK*PC_KI));
            PitComP = GK*PC_KP*SpdErr;
            PitComI = GK*PC_KI*IntSpdErr;
            PitComT = PitComP + PitComI;
            PitComT = fminf(fmaxf(PitComT, PC_MinPit), PC_MaxPit);
            for(int k=0;k<NumBl;k++){
                float PitRate = (PitComT - BlPitch[k])/ElapTime;
                PitRate = fminf(fmaxf(PitRate, -PC_MaxRat), PC_MaxRat);
                PitCom[k] = BlPitch[k] + PitRate*ElapTime;
                PitCom[k] = fminf(fmaxf(PitCom[k], PC_MinPit), PC_MaxPit);
            }
            LastTimePC = Time;
        }
        avrSWAP[41]=PitCom[0]; avrSWAP[42]=PitCom[1]; avrSWAP[43]=PitCom[2]; avrSWAP[44]=PitCom[0]; // (42)(43)(44)(45)

        if(g_dump && g_fp) fprintf(g_fp,"%.9e %.9e %.9e %.9e %.9e %.9e %.9e %.9e %.9e\n",
            (double)Time,(double)GenSpeed,(double)GenSpeedF,(double)LastGenTrq,(double)SpdErr,(double)IntSpdErr,(double)PitComP,(double)PitComI,(double)PitCom[0]);
        LastTime = Time;
    }
    *aviFAIL = 0;
}
