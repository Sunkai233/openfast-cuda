// adk_extptfm_condense.cpp
// Bit-identical C++ mirror of ExtPtfm (super-element) C/D output-matrix condensation:
//   CMat(:,1:n2)     = matmul(M12, K22)
//   CMat(:,n2+1:nX)  = matmul(M12, C22) - C12
//   DMat(:,7:12)     = -C11 + matmul(M12, C21)
//   DMat(:,13:18)    = -M11 + matmul(M12, M21)
// Source: openfast/modules/extptfm/src/ExtPtfm_MCKF.f90  (SetStateMatrices)
// Build: g++ -O2 -ffp-contract=off  ;  ReKi = double.
//
// Shapes: M12(6,n2), K22(n2,n2), C22(n2,n2), C12(6,n2),
//         C21(n2,6), M21(n2,6), C11(6,6), M11(6,6).
// All matrices are column-major (Fortran): X(i,j) at index (j*rows + i), 0-based.
// gfortran built-in matmul(A,B)(i,j) = sum_k A(i,k)*B(k,j), k ascending 1..K.

extern "C" {

// Helper: column-major index
static inline long IDX(int i, int j, int rows) { return (long)j * rows + i; }

// out(6 x ncols) = matmul(M12(6 x n2), B(n2 x ncols))  [optionally minus Csub]
// We expose the four pieces via one routine producing CMat(6 x nX) and DMat(6 x nU=18).
// To keep the test simple we compute the full CMat and DMat blocks that involve matmul.
//
// Inputs are the already-extracted submatrices.
void adk_extptfm_condense(const int n2,
                          const double* M12,   // (6 x n2)
                          const double* K22,   // (n2 x n2)
                          const double* C22,   // (n2 x n2)
                          const double* C12,   // (6 x n2)
                          const double* C21,   // (n2 x 6)
                          const double* M21,   // (n2 x 6)
                          const double* C11,   // (6 x 6)
                          const double* M11,   // (6 x 6)
                          // outputs:
                          double* CMat_blk1,   // (6 x n2)  = matmul(M12,K22)
                          double* CMat_blk2,   // (6 x n2)  = matmul(M12,C22) - C12
                          double* DMat_712,    // (6 x 6)   = -C11 + matmul(M12,C21)
                          double* DMat_1318)   // (6 x 6)   = -M11 + matmul(M12,M21)
{
    const int nrow = 6;

    // CMat_blk1 = matmul(M12(6,n2), K22(n2,n2)) -> (6 x n2)
    for (int j = 0; j < n2; ++j)
        for (int i = 0; i < nrow; ++i) {
            double acc = 0.0;
            for (int k = 0; k < n2; ++k)
                acc += M12[IDX(i, k, nrow)] * K22[IDX(k, j, n2)];
            CMat_blk1[IDX(i, j, nrow)] = acc;
        }

    // CMat_blk2 = matmul(M12, C22) - C12  -> (6 x n2)
    for (int j = 0; j < n2; ++j)
        for (int i = 0; i < nrow; ++i) {
            double acc = 0.0;
            for (int k = 0; k < n2; ++k)
                acc += M12[IDX(i, k, nrow)] * C22[IDX(k, j, n2)];
            CMat_blk2[IDX(i, j, nrow)] = acc - C12[IDX(i, j, nrow)];
        }

    // DMat_712 = -C11 + matmul(M12(6,n2), C21(n2,6)) -> (6 x 6)
    for (int j = 0; j < 6; ++j)
        for (int i = 0; i < nrow; ++i) {
            double acc = 0.0;
            for (int k = 0; k < n2; ++k)
                acc += M12[IDX(i, k, nrow)] * C21[IDX(k, j, n2)];
            // Fortran: -C11 + matmul(...)  => evaluated as (-C11(i,j)) + acc
            DMat_712[IDX(i, j, nrow)] = -C11[IDX(i, j, nrow)] + acc;
        }

    // DMat_1318 = -M11 + matmul(M12, M21) -> (6 x 6)
    for (int j = 0; j < 6; ++j)
        for (int i = 0; i < nrow; ++i) {
            double acc = 0.0;
            for (int k = 0; k < n2; ++k)
                acc += M12[IDX(i, k, nrow)] * M21[IDX(k, j, n2)];
            DMat_1318[IDX(i, j, nrow)] = -M11[IDX(i, j, nrow)] + acc;
        }
}

} // extern "C"
