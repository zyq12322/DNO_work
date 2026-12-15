#ifndef DNO_TIME_INTEGRAL_H
#define DNO_TIME_INTEGRAL_H

#include "DNO_calc_OE.h"
#include "DNO_output_control.h"

#include <vector>
#include <complex>
#include <cstddef>

// Fourier-space DNO state.
struct DNOState {
    std::vector<std::complex<double>> eta_hat; // eta coefficients
    std::vector<std::complex<double>> xi_hat;  // xi coefficients
};

// Result of one adaptive RK45 attempt.
struct RK45AttemptResult {
    bool accepted;   // true if the step met the error tolerance
    double new_dt;   // suggested next step size
    double err_norm; // weighted RMS of the embedded error estimate
};

// Dormand-Prince RK45(5(4)) single step.
// The error tolerance is weighted by rtol/atol. On acceptance the state is
// advanced and the last stage derivative is cached for FSAL reuse; on rejection
// the state is left unchanged.
RK45AttemptResult rk45_step(
    double t, double dt,
    DNOState& state,
    double rtol, double atol,
    double safety = 0.9,
    double min_factor = 0.2,
    double max_factor = 5.0);

// Classical four-stage RK4 single step. State is updated in place.
void rk4_step(double t, double dt, DNOState& state);

// Integrate state from g_cfg.t0 to g_cfg.t_end using the time-integration
// settings in g_cfg:
//   dt_init, filter_dt, rtol, atol, max_steps, method.
// Steps are shortened so they do not cross a filter time or t_end.
// Returns the number of accepted/completed steps.
size_t dno_time_integrate(DNOState& state);

#endif // DNO_TIME_INTEGRAL_H
