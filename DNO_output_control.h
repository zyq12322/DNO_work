#ifndef DNO_OUTPUT_CONTROL_H
#define DNO_OUTPUT_CONTROL_H

#include "DNO_calc_OE.h"

#include <vector>
#include <complex>
#include <fstream>
#include <memory>

// Records eta, xi, beta and the energy/momentum/volume diagnostics (EVI).
// Output files are opened and truncated by the constructor when recording is
// enabled. All working vectors are reused from the global g_buf.
// File formats:
//   eta/xi/beta: header "0,x0,...,xN-1", then rows "t,f(x0),...,f(xN-1)"
//   EVI: rows "t,Ek,Ep,I,V"
class DNOOutputRecorder {
public:
    DNOOutputRecorder();

    // True when output recording is enabled.
    bool enabled() const noexcept { return record_; }

    // True when recording is enabled and t has reached the next output time
    // within a 1e-14 tolerance.
    bool due(double t) const noexcept {
        return record_ && t >= next_t - 1e-14;
    }

    // Write one output row at time t. eta_hat/xi_hat are Fourier coefficients;
    // beta and gamma are obtained from g_cfg.bc_func(t).
    void record(double t,
                const std::vector<std::complex<double>>& eta_hat,
                const std::vector<std::complex<double>>& xi_hat);

private:
    bool record_ = false; // recording is enabled
    double next_t = 0.0;  // next due time

    std::ofstream eta_out;
    std::ofstream xi_out;
    std::ofstream beta_out;
    std::ofstream evi_out;
};

extern std::unique_ptr<DNOOutputRecorder> recorder;

#endif // DNO_OUTPUT_CONTROL_H
