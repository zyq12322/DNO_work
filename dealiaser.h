// dealiaser.h
#ifndef DEALIASER_H
#define DEALIASER_H

#include <fftw3.h>
#include <complex>
#include <memory>
#include <cstddef>
#include <stdexcept>



class Dealiaser1D {
public:
    // N must be even
    Dealiaser1D(size_t N, unsigned planner_effort = FFTW_MEASURE);
    ~Dealiaser1D();

    // Disable copy and assignment
    Dealiaser1D(const Dealiaser1D&) = delete;
    Dealiaser1D& operator=(const Dealiaser1D&) = delete;
    Dealiaser1D(Dealiaser1D&&) = delete;
    Dealiaser1D& operator=(Dealiaser1D&&) = delete;
    

    // Main interface:
    // a, b: input arrays (physical or Fourier according to input_physical)
    // input_physical: false -> a, b are in Fourier space; true -> in physical space
    // output_physical: false -> result in Fourier space; true -> in physical space
    // result: output array (must be pre-allocated, length N; may alias a or b)
    void operator()(const std::complex<double>* a,
                    const std::complex<double>* b,
                    bool input_physical,
                    bool output_physical,
                    std::complex<double>* result);

private:
    size_t N;          // original length (must be even)
    size_t K;          // padded length = 3*N/2
    size_t half;       // N/2
    double scale;   // scale factor = K / N = 1.5

    // Work arrays of original size N
    std::complex<double>* work_orig;
    std::complex<double>* a_hat;
    std::complex<double>* b_hat;
    std::complex<double>* result_hat;

    // Work arrays of padded size K
    std::complex<double>* a_hat_pad;
    std::complex<double>* b_hat_pad;
    std::complex<double>* a_pad;
    std::complex<double>* b_pad;
    std::complex<double>* prod_pad;
    std::complex<double>* prod_hat_pad;

    // FFTW plans
    fftw_plan fwd_orig_a;   // forward FFT for a (original size)
    fftw_plan fwd_orig_b;   // forward FFT for b (original size)
    fftw_plan inv_orig;     // inverse FFT for result (original size)
    fftw_plan inv_pad_a;    // inverse FFT for padded a_hat -> a_pad
    fftw_plan inv_pad_b;    // inverse FFT for padded b_hat -> b_pad
    fftw_plan fwd_pad;      // forward FFT for product in padded physical space

    // Helper functions
    void pad_and_copy(const std::complex<double>* src, std::complex<double>* dst);
    void truncate_and_copy(const std::complex<double>* src, std::complex<double>* dst);
};

// 1D alias used by the global dealiaser instance.
using Dealiaser = Dealiaser1D;

// Global 1D dealiaser; initialized by the application.
extern std::unique_ptr<Dealiaser> dealiaser;

#endif // DEALIASER_H