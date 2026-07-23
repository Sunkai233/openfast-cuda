// adk_aerodisk_loads.cpp
// Bit-identical C++ mirror of AeroDisk load calculation from force/moment coefficients:
//   tmp1   = real(halfRhoA,SiKi) * VRel_xd * VRel_xd
//   Force  = tmp1 * C_F
//   Moment = tmp1 * real(RotorRad,SiKi) * C_M
//   AeroForce_global  = Force(1)*x_hat + Force(2)*y_hat + Force(3)*z_hat
//   AeroMoment_global = Moment(1)*x_hat + Moment(2)*y_hat + Moment(3)*z_hat
// Source: openfast/modules/aerodisk/src/AeroDisk.f90  (ADsk_CalcOutput, lines ~494-511)
// Build: g++ -O2 -ffp-contract=off
//
// CRITICAL precision: SiKi = float (real(4)); ReKi/DbKi = double.
//   SiKi: x_hat, y_hat, z_hat, VRel_xd, C_F, C_M, Force, Moment, tmp1
//   ReKi: halfRhoA, RotorRad  (converted to SiKi via real(.,SiKi) before use)
// The whole force chain is single-precision arithmetic.
// The global projection (Force(i)*x_hat etc.) is single*single; the result is
// stored into a double mesh field in Fortran, so we output it as double = (single result).

extern "C" {

void adk_aerodisk_loads(const double halfRhoA,   // ReKi
                        const float  VRel_xd,    // SiKi
                        const double RotorRad,   // ReKi
                        const float* C_F,        // SiKi [3]
                        const float* C_M,        // SiKi [3]
                        const float* x_hat,      // SiKi [3]
                        const float* y_hat,      // SiKi [3]
                        const float* z_hat,      // SiKi [3]
                        float* Force,            // SiKi [3] out (disk coords)
                        float* Moment,           // SiKi [3] out (disk coords)
                        double* AeroForce,       // ReKi [3] out (global)
                        double* AeroMoment)      // ReKi [3] out (global)
{
    // tmp1 = real(halfRhoA,SiKi) * VRel_xd * VRel_xd   (all single)
    float tmp1 = (float)halfRhoA * VRel_xd * VRel_xd;

    // Force(1:3) = tmp1 * C_F(1:3)   (single)
    for (int i = 0; i < 3; ++i)
        Force[i] = tmp1 * C_F[i];

    // Moment(1:3) = tmp1 * real(RotorRad,SiKi) * C_M(1:3)   (single, left assoc)
    float rr = (float)RotorRad;
    for (int i = 0; i < 3; ++i)
        Moment[i] = tmp1 * rr * C_M[i];

    // Global projection: Force(1)*x_hat + Force(2)*y_hat + Force(3)*z_hat
    // single arithmetic, then stored to double mesh field => promote final single to double.
    for (int i = 0; i < 3; ++i) {
        float f = Force[0]*x_hat[i] + Force[1]*y_hat[i] + Force[2]*z_hat[i];
        AeroForce[i] = (double)f;
    }
    for (int i = 0; i < 3; ++i) {
        float m = Moment[0]*x_hat[i] + Moment[1]*y_hat[i] + Moment[2]*z_hat[i];
        AeroMoment[i] = (double)m;
    }
}

} // extern "C"
