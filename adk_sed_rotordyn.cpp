// adk_sed_rotordyn.cpp
// Bit-identical C++ mirror of SimpleElastoDyn rotor (drivetrain) acceleration:
//   GenTrqLSS = GBoxRatio * GenTrq
//   BrkTrqLSS = GBoxRatio * HSSBrTrq
//   AeroTrq   = dot_product(Moment(:,1), HubPt_X(1:3))   ! torque about hub X
//   ddot_psi  = (AeroTrq - GenTrqLSS - BrkTrqLSS) / J_DT
// Source: openfast/modules/simple-elastodyn/src/SED.f90  (SED_CalcContStateDeriv, GenDOF=.true.)
// Build: g++ -O2 -ffp-contract=off
// ReKi/R8Ki = double in this build.
//
// dot_product over 3 elements: Fortran accumulates k=1,2,3 ascending; mirror that order.

extern "C" {

// Returns the rotor (azimuth) acceleration dxdt%QDT(DOF_Az).
// Moment is the 3-vector u%HubPtLoad%Moment(:,1); HubX is m%HubPt_X(1:3).
double adk_sed_rotoraccel(const double GBoxRatio,
                          const double GenTrq,
                          const double HSSBrTrq,
                          const double* Moment,   // [3]
                          const double* HubX,     // [3]
                          const double J_DT)
{
    double GenTrqLSS = GBoxRatio * GenTrq;
    double BrkTrqLSS = GBoxRatio * HSSBrTrq;

    // AeroTrq = dot_product(Moment, HubX), ascending accumulation
    double AeroTrq = 0.0;
    AeroTrq = AeroTrq + Moment[0] * HubX[0];
    AeroTrq = AeroTrq + Moment[1] * HubX[1];
    AeroTrq = AeroTrq + Moment[2] * HubX[2];

    return (AeroTrq - GenTrqLSS - BrkTrqLSS) / J_DT;
}

} // extern "C"
