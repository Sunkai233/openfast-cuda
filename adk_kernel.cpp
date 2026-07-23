// adk_kernel.cpp — AeroDyn 全核心计算的纯 C++ 内核(extern "C",供 Fortran OpenFAST 经 ISO_C_BINDING 调用替换)。
// 全部 = 已对真 Fortran 逐位验证(0 误差)的我们金字塔公式:BEMT 诱导 + DBEMT 动态入流 + UA HGM 动失速(deriv+output)。
// 目的:完整 OpenFAST 气弹仿真里让 AeroDyn 跑我们的内核,复杂风压力测试,时序与原版完全一致。
#include <cmath>
#include <cstdio>
#pragma STDC FP_CONTRACT OFF
#pragma GCC optimize ("fp-contract=off")
static const double PI=3.14159265358979323846, TwoByPi=2.0/PI, TwoPi=2.0*PI, piBy2=PI/2.0;
static double addsub2pi(double bef,double val){ while(val-bef>PI)val-=TwoPi; while(bef-val>PI)val+=TwoPi; return val; } // NWTC AddOrSub2Pi
static bool eqrn(double a,double b){ const double Tol=100.0*2.220446049250313e-16/2.0; double frac=fmax(fabs(a+b),1.0); return fabs(a-b)<=frac*Tol; } // NWTC EqualRealNos: |a-b|<=max(|a+b|,1)*50*eps
static double fsign(double a,double b){ return b>=0.0?fabs(a):-fabs(a); } // Fortran sign(a,b)

// ===== ADK 配置(被 adk_bemt_induction 显式调用 → linker 必链接, 不依赖 constructor) =====
#include <cstdlib>
#include <cstring>
struct ADKCfg { int backend, precision, diff, gpu_reduce; };
ADKCfg g_adk = {0,0,0,0};                           // 默认 = 原版(CPU/DOUBLE/不可微/THREAD)
static void adk_init(){
   static bool done=false; if(done) return; done=true;
   const char* fn=getenv("ADK_AD_DAT"); if(!fn) return;     // 没指定 → 全默认(逐位一致)
   FILE* f=fopen(fn,"r"); if(!f) return; char line[512];
   while(fgets(line,sizeof(line),f)){ char v[64],k[96];
     if(sscanf(line,"%63s %95s",v,k)==2 && strncmp(k,"ADK_",4)==0){    // 只认 ADK_* 字段
       if(strstr(k,"ADK_Precision"))      g_adk.precision =strstr(v,"FLOAT")?1:0;
       else if(strstr(k,"ADK_Backend"))   g_adk.backend   =strstr(v,"GPU")?1:0;
       else if(strstr(k,"ADK_Diff"))      g_adk.diff      =(!strcmp(v,"True")||!strcmp(v,"TRUE"))?1:0;
       else if(strstr(k,"ADK_GPUReduce")) g_adk.gpu_reduce =strstr(v,"BLOCK")?1:0; }}
   fclose(f);
   fprintf(stderr,"[ADK] read %s -> precision=%s backend=%s diff=%s reduce=%s\n", fn,
     g_adk.precision?"FLOAT":"DOUBLE", g_adk.backend?"GPU":"CPU", g_adk.diff?"True":"False", g_adk.gpu_reduce?"BLOCK":"THREAD");
}

extern "C" {

// ===== BEMT 诱导(替换 Transform_ClCd_to_CxCy + getHubTipLossCorrection + inductionFactors0,BEM_Mod=2D)=====
void adk_bemt_induction(
    const double* phi_, const double* Vx_, const double* Vy_, const double* rlocal_, const double* chord_,
    const double* Cl_, const double* Cd_, const double* hubLossConst_, const double* tipLossConst_,
    const int* numBlades_, const int* useAIDrag_, const int* useTIDrag_, const int* useTanInd_,
    double* ResidualVal, double* Cx_out, double* Cy_out, double* F_out,
    double* a_out, double* ap_out, double* k_out, double* kp_out, int* isvalid_out)
{
    adk_init();   // 首次进入读 ADK 配置(显式调用 → 强引用 adk_init/g_adk, linker 必链接, 不靠 constructor)
    double phi=*phi_, Vx=*Vx_, Vy=*Vy_, r=*rlocal_, chord=*chord_, Cl=*Cl_, Cd=*Cd_;
    double hubLC=*hubLossConst_, tipLC=*tipLossConst_;
    int B=*numBlades_, useAIDrag=*useAIDrag_, useTIDrag=*useTIDrag_, useTanInd=*useTanInd_;
    double sphi=sin(phi), cphi=cos(phi);
    double Cx = useAIDrag ? Cl*cphi+Cd*sphi : Cl*cphi;
    double Cy = useTIDrag ? Cl*sphi-Cd*cphi : Cl*sphi;
    double sa=fabs(sphi), Ftip=1.0, Fhub=1.0;
    if(sa>0.0){ Ftip=TwoByPi*acos(fmin(1.0,exp(-tipLC/sa))); Fhub=TwoByPi*acos(fmin(1.0,exp(-hubLC/sa))); }
    double F=Ftip*Fhub; F=fmax(F,1e-4);
    double sigma_p=(double)B*chord/(2.0*PI*r);
    double k=sigma_p*Cx/4.0/F/sphi/sphi;
    bool mom=(phi>0.0&&Vx>=0.0)||(phi<0.0&&Vx<0.0);
    const double IndLim=1000000.0;
    double a; bool valid=true;
    if(mom){
        if(k<=2.0/3.0){ if(eqrn(k,-1.0)) a=-fsign(IndLim,1.0+k); else a=k/(1.0+k); if(k<-1.0) valid=false; }
        else{ double t=2.0*F*k,g1=t-(10.0/9.0-F),g2=t-(4.0/3.0-F)*F,g3=t-(25.0/9.0-2.0*F);
              a=(fabs(g3)<1e-6)?1.0-0.5/sqrt(g2):(g1-sqrt(fabs(g2)))/g3; } }
    else { if(eqrn(k,1.0)){ valid=false; a=IndLim; } else a=k/(k-1.0); if(k<=1.0) valid=false; }
    *isvalid_out = valid?1:0;
    double kp=0.0, ap=0.0;
    if(useTanInd){
        if(eqrn(cphi,0.0)){ ap=-1.0; kp=fsign(IndLim,Cy*sphi)*fsign(1.0,Vx); }
        else{ kp=sigma_p*Cy/(4.0*F*sphi*cphi); if(Vx<0.0)kp=-kp; ap=eqrn(kp,1.0)?fsign(IndLim,1.0-kp):kp/(1.0-kp); } }
    double lambda_r=Vy/Vx, fzero;
    if(mom){ fzero=eqrn(a,1.0)?-cphi/lambda_r*(1.0-kp):sphi/(1.0-a)-cphi/lambda_r*(1.0-kp); }
    else   { fzero=sphi*(1.0-k)-cphi/lambda_r*(1.0-kp); }
    if(g_adk.precision==1){ // ADK_Precision=FLOAT → 生产路径(输出 float 精度); 默认 DOUBLE → 认证逐位一致
        a=(float)a; ap=(float)ap; k=(float)k; kp=(float)kp; Cx=(float)Cx; Cy=(float)Cy; F=(float)F; fzero=(float)fzero;
    }
    *ResidualVal=fzero; *Cx_out=Cx; *Cy_out=Cy; *F_out=F; *a_out=a; *ap_out=ap; *k_out=k; *kp_out=kp;
}

// ===== DBEMT 动态入流(替换 DBEMT_UpdateStates finite-diff,per indx)=====
void adk_dbemt_step(const double* vs1_,const double* vs2_,const double* tau1_,const double* tau2_,
    const double* ktau_,const double* dt_,const double* k0ye_, double* vind_1, double* vind)
{
    double vs1=*vs1_,vs2=*vs2_,tau1=*tau1_,tau2=*tau2_,ktau=*ktau_,dt=*dt_,k0ye=*k0ye_;
    double B=(vs2-vs1)/dt, A=vs1+B*k0ye*tau1, C0=*vind_1-A+B*tau1;
    double v1n=C0*exp(-dt/tau1)+A+B*(dt-tau1);
    double C0_2=*vind-C0/(1.0-ktau)-A+B*(tau1+tau2);
    double vn=C0_2*exp(-dt/tau2)+A+B*(dt-tau1-tau2)+(C0/(1.0-ktau))*exp(-dt/tau1);
    if(g_adk.precision==1){ v1n=(float)v1n; vn=(float)vn; }   // ADK_Precision=FLOAT 生产路径
    *vind_1=v1n; *vind=vn;
}

// ===== UA HGM 状态导数(替换 UA_CalcContStateDeriv HGM 分支 dx1-dx5,含 ShedEffect)=====
void adk_ua_hgm_deriv(const double* x1_,const double* x2_,const double* x3_,const double* x4_,
    const double* a34_,const double* aE_,const double* Tu_,const double* TuOm_,const double* Tp_,const double* Tf0_,
    const double* b1_,const double* b2_,const double* A1_,const double* A2_,const double* cla_,const double* a0_,
    const double* fsaF_,const int* shed_, double* dx1,double* dx2,double* dx3,double* dx4,double* dx5)
{
    double x1=*x1_,x2=*x2_,x3=*x3_,x4=*x4_,a34=*a34_,aE=*aE_,Tu=*Tu_,TuOm=*TuOm_,Tp=*Tp_,Tf0=*Tf0_;
    double b1=*b1_,b2=*b2_,A1=*A1_,A2=*A2_,cla=*cla_,a0=*a0_,fsaF=*fsaF_;
    if(*shed_){
        double a34_1=(fabs(A1)>1e-10)?addsub2pi(x1/A1,a34):a34;
        *dx1=-b1/Tu*x1 + b1*A1/Tu*a34_1;
        double a34_2=(fabs(A2)>1e-10)?addsub2pi(x2/A2,a34):a34;
        *dx2=-b2/Tu*x2 + b2*A2/Tu*a34_2;
    } else { *dx1=0.0; *dx2=0.0; }
    double aE1=addsub2pi(a0,aE);
    double Clp=cla*(aE1-a0)+PI*TuOm;
    *dx3=(Clp-x3)/Tp;
    *dx4=(fsaF-x4)/Tf0;
    *dx5=0.0;
}

// ===== UA HGM 输出(替换 UA_CalcOutput HGM 分支,完整 Branlard Eq.16-20)=====
void adk_ua_hgm_output(const double* x4_,const double* fsaE_,const double* clfs_,const double* cla_,const double* a0_,
    const double* aE_,const double* a34_,const double* CdE_,const double* CmE_,const double* Cd0_,
    const double* TuOm_,const double* alpha_, double* Cl,double* Cd,double* Cm,double* Cn,double* Cc)
{
    double x4=*x4_,fsaE=*fsaE_,clfs=*clfs_,cla=*cla_,a0=*a0_,aE=*aE_,a34=*a34_,CdE=*CdE_,CmE=*CmE_,Cd0=*Cd0_,TuOm=*TuOm_,al=*alpha_;
    double aE1=addsub2pi(a0,aE);                              // AddOrSub2Pi(alpha0,alphaE)
    double cl_fa=(aE1-a0)*cla;
    double cl_circ=x4*cl_fa+(1.0-x4)*clfs;                    // Eq.19
    *Cl=cl_circ+PI*TuOm;                                      // Eq.16
    double ddf=0.5*(sqrt(fsaE)-sqrt(x4))-0.25*(fsaE-x4);     // Eq.20
    double cd_tors=cl_circ*TuOm;
    double aE2=addsub2pi(a34,aE1);                            // AddOrSub2Pi(alpha_34,alphaE)
    *Cd=CdE+(a34-aE2)*cl_circ+(CdE-Cd0)*ddf+cd_tors;        // Eq.17
    *Cm=CmE-piBy2*TuOm;                                       // Eq.18
    *Cn=(*Cl)*cos(al)+(*Cd)*sin(al);
    *Cc=(*Cl)*sin(al)-(*Cd)*cos(al);
    if(g_adk.precision==1){ *Cl=(float)*Cl; *Cd=(float)*Cd; *Cm=(float)*Cm; *Cn=(float)*Cn; *Cc=(float)*Cc; } // FLOAT 生产路径
}

// ===== FVW 自由涡尾流 Biot-Savart(替换 FVW_BiotSavart.f90 ui_seg,Van Garrel + 5 正则化)=====
// 数组 column-major(Fortran):CPs(3,nCP),SegPoints(3,nSegP),SegConnct(4,nSeg),SegGamma/RegParam(nSeg),Uind_out(3,nCP)。索引 1-based。
// GPU build(-DADK_FVW_GPU)排除此 CPU 版,由 adk_fvw_gpu.cu 提供 GPU adk_fvw_uiseg。
#ifndef ADK_FVW_GPU
void adk_fvw_uiseg(const int* iCPStart_,const int* iCPEnd_,const double* CPs,
    const int* iSegStart_,const int* iSegEnd_,const double* SegPoints,const int* SegConnct,
    const double* SegGamma,const int* RegFunction_,const double* RegParam,double* Uind_out)
{
    int iCPStart=*iCPStart_,iCPEnd=*iCPEnd_,iSegStart=*iSegStart_,iSegEnd=*iSegEnd_,RegFunction=*RegFunction_;
    // dump 一次最大的 ui_seg 调用(OLAF 尾流发展后),供 GPU benchmark 用
    static bool dumped=false;
    if(!dumped && (iSegEnd-iSegStart+1)>3000 && (iCPEnd-iCPStart+1)>100){
        dumped=true; int maxip=0;
        for(int is=iSegStart; is<=iSegEnd; is++){ int p1=SegConnct[(is-1)*4+0],p2=SegConnct[(is-1)*4+1]; if(p1>maxip)maxip=p1; if(p2>maxip)maxip=p2; }
        FILE* fp=fopen("/data2/openfast_jax_v2/fvw_dump.bin","wb");
        if(fp){ int hdr[6]={iCPStart,iCPEnd,iSegStart,iSegEnd,RegFunction,maxip};
            fwrite(hdr,sizeof(int),6,fp);
            fwrite(CPs,sizeof(double),3*iCPEnd,fp);
            fwrite(SegPoints,sizeof(double),3*maxip,fp);
            fwrite(SegConnct,sizeof(int),4*iSegEnd,fp);
            fwrite(SegGamma,sizeof(double),iSegEnd,fp);
            fwrite(RegParam,sizeof(double),iSegEnd,fp);
            fclose(fp);
            fprintf(stderr,"[ADK FVW dump] nCP=%d nSeg=%d maxip=%d Reg=%d\n",iCPEnd-iCPStart+1,iSegEnd-iSegStart+1,maxip,RegFunction);
        }
    }
    const double PREC=2.220446049250313e-16/100.0; // epsilon(R8Ki)/100
    const double MINDENOM=0.0, MIN_EXP=-10.0, fourpi_inv=0.25/PI;
    for(int icp=iCPStart; icp<=iCPEnd; icp++){
        const double* CP=&CPs[(icp-1)*3]; double* Uo=&Uind_out[(icp-1)*3];
        for(int is=iSegStart; is<=iSegEnd; is++){
            double Ux=0.0,Uy=0.0,Uz=0.0;
            int ip1=SegConnct[(is-1)*4+0], ip2=SegConnct[(is-1)*4+1];
            const double* P1=&SegPoints[(ip1-1)*3]; const double* P2=&SegPoints[(ip2-1)*3];
            double xa=CP[0]-P1[0],ya=CP[1]-P1[1],za=CP[2]-P1[2];
            double xb=CP[0]-P2[0],yb=CP[1]-P2[1],zb=CP[2]-P2[2];
            double norm_a=sqrt(xa*xa+ya*ya+za*za), norm_b=sqrt(xb*xb+yb*yb+zb*zb);
            double denom=norm_a*norm_b*(norm_a*norm_b + xa*xb+ya*yb+za*zb);
            if(denom>PREC){
                double cx=ya*zb-za*yb, cy=za*xb-xa*zb, cz=xa*yb-ya*xb;
                double norm2_orth=cx*cx+cy*cy+cz*cz;
                if(norm2_orth>PREC){
                    double norm2_r0=(xa-xb)*(xa-xb)+(ya-yb)*(ya-yb)+(za-zb)*(za-zb);
                    if(norm2_r0>PREC){
                        double G=SegGamma[is-1], Kv;
                        if(RegFunction==0){                                  // None
                            Kv=G*fourpi_inv*(norm_a+norm_b)/(denom+MINDENOM);
                        } else if(RegFunction==4){                           // Offset
                            double rp=RegParam[is-1], d2=denom+rp*rp*norm2_r0;
                            Kv=G*fourpi_inv*(norm_a+norm_b)/(d2+MINDENOM);
                        } else {
                            double no=norm2_orth/norm2_r0, rp=RegParam[is-1], r_bar2=no/(rp*rp), Kr;
                            if(RegFunction==1){ Kr=(r_bar2<1.0)?r_bar2:1.0; }                  // Rankine
                            else if(RegFunction==2){ double ev=-1.25643*r_bar2; Kr=(ev<MIN_EXP)?1.0:1.0-exp(ev); } // LambOseen
                            else { Kr=r_bar2/sqrt(1.0+r_bar2*r_bar2); }                        // Vatistas n=2
                            Kv=G*fourpi_inv*Kr*(norm_a+norm_b)/(denom+MINDENOM);
                        }
                        Ux=Kv*cx; Uy=Kv*cy; Uz=Kv*cz;
                    }
                }
            }
            Uo[0]+=Ux; Uo[1]+=Uy; Uo[2]+=Uz;
        }
    }
}
#endif // ADK_FVW_GPU

} // extern "C"
