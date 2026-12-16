#ifndef DNO_OUTPUT_CONTROL_H
#define DNO_OUTPUT_CONTROL_H

#include "DNO_calc_OE.h"

#include <vector>
#include <complex>
#include <fstream>
#include <memory>

// Records eta, xi, beta and the energy/momentum/volume diagnostics (EVI).
// Output files are opened and truncated by the constructor when g_cfg.out_on
// is true. In that case g_cfg.out_dt must be positive and g_cfg.x_axis must
// not be empty. All working vectors are reused from the global g_buf.
// File formats:
//   eta/xi/beta: header "0,x0,...,xN-1", then rows "t,f(x0),...,f(xN-1)"
//   EVI: rows "t,Ek,Ep,I,V"
class DNOOutputRecorder {
public:
    DNOOutputRecorder();

    // True when output recording is enabled (g_cfg.out_on).
    bool enabled() const noexcept { return g_cfg.out_on; }

    // True when g_cfg.out_on is set and t has reached the next output time
    // within a 1e-14 tolerance.
    bool due(double t) const noexcept {
        return g_cfg.out_on && t >= next_t - 1e-14;
    }

    // Time of the next scheduled output record.
    double next_time() const noexcept { return next_t; }

    // Write one output row at time t. eta_hat/xi_hat are Fourier coefficients;
    // beta and gamma are obtained from g_cfg.bc_func(t).
    void record(double t,
                const std::vector<std::complex<double>>& eta_hat,
                const std::vector<std::complex<double>>& xi_hat);

private:
    double next_t = 0.0;  // next due time

    std::ofstream eta_out;
    std::ofstream xi_out;
    std::ofstream beta_out;
    std::ofstream evi_out;
};

extern std::unique_ptr<DNOOutputRecorder> recorder;

#endif // DNO_OUTPUT_CONTROL_H
