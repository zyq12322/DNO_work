#ifndef DNO_OUTPUT_CONTROL_H
#define DNO_OUTPUT_CONTROL_H

#include "DNO_calc_OE.h"

#include <vector>
#include <complex>
#include <fstream>
#include <memory>

// Writes eta, xi, beta and EVI time history.
// Buffers are reused from the global g_buf.
class DNOOutputRecorder {
public:
    DNOOutputRecorder();

    bool enabled() const noexcept { return record_; }

    bool due(double t) const noexcept {
        return record_ && t >= next_t - 1e-14;
    }

    void record(double t,
                const std::vector<std::complex<double>>& eta_hat,
                const std::vector<std::complex<double>>& xi_hat);

private:
    bool record_ = false;
    double next_t = 0.0;

    std::ofstream eta_out;
    std::ofstream xi_out;
    std::ofstream beta_out;
    std::ofstream evi_out;
};

extern std::unique_ptr<DNOOutputRecorder> recorder;

#endif // DNO_OUTPUT_CONTROL_H
