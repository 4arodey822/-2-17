#ifndef NORMS_H
#define NORMS_H

double CalcNormNev(double* A, double* b, double* x, int n, int num_threads);
double CalcErNorm(double* x, int n, int num_threads);

#endif