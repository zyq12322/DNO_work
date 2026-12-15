#ifndef DNO_TIME_INTEGRAL_H
#define DNO_TIME_INTEGRAL_H

#include "DNO_calc_OE.h"
#include "DNO_output_control.h"

#include <vector>
#include <complex>
#include <cstddef>

// DNO state: Fourier coefficients of eta and xi
struct DNOState {
    std::vector<std::complex<double>> eta_hat;
    std::vector<std::complex<double>> xi_hat;
};

// Time integration method
enum class TimeIntegrationMethod {
    RK45Adaptive,
    RK4Fixed
};

// Result of one adaptive RK45 attempt
struct RK45AttemptResult {
    bool accepted;
    double new_dt;
    double err_norm;
};

// Dormand-Prince RK45(5(4)) single step.
// On acceptance state is advanced; on rejection state is unchanged.
RK45AttemptResult rk45_step(
    double t, double dt,
    DNOState& state,
    double rtol, double atol,
    double safety = 0.9,
    double min_factor = 0.2,
    double max_factor = 5.0);

// Classical RK4 single step. State is updated in place.
void rk4_step(double t, double dt, DNOState& state);

// Integrate from g_cfg.t0 to g_cfg.t_end.
// RK45Adaptive: adaptive step, dt_init is the initial step, rtol/atol used.
// RK4Fixed: fixed step, dt_init is the step, rtol/atol unused.
size_t dno_time_integrate(
    DNOState& state,
    double dt_init,
    double filter_dt,
    double rtol,
    double atol,
    size_t max_steps = 100000,
    TimeIntegrationMethod method = TimeIntegrationMethod::RK45Adaptive);

#endif // DNO_TIME_INTEGRAL_H
