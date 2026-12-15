#ifndef VAR_OP_FUNCTION_H
#define VAR_OP_FUNCTION_H

// 1D FFT, numerical quadrature and low-pass filtering utilities.
#include <cmath>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <fftw3.h>
#include <complex>
#include <utility>
#include <memory>

const std::complex<double> ImUnit(0.0, 1.0);

/**
 * @brief Converts a real-valued vector to a complex-valued vector.
 *
 * Constructs a complex vector whose real part is given by the input
 * vector and whose imaginary part is zero:
 *
 *     real_vec[i] -> real_vec[i] + 0i
 *
 * @param real_vec Input real-valued vector.
 *
 * @return A complex-valued vector with identical real components and
 *         zero imaginary components.
 */
inline std::vector<std::complex<double>>
double_to_complex_real(const std::vector<double>& real_vec)
{
    std::vector<std::complex<double>> complex_vec;
    complex_vec.reserve(real_vec.size());

    for (double val : real_vec)
    {
        complex_vec.emplace_back(val, 0.0);
    }

    return complex_vec;
}
/**
 * @brief Generates evenly spaced points over a specified interval.
 *
 * Similar to NumPy's linspace().
 *
 * If endpoint is true, the generated sequence includes both
 * start and end values:
 *
 *     [start, ..., end]
 *
 * Otherwise, the sequence excludes the endpoint:
 *
 *     [start, ..., end)
 *
 * @param start Starting value of the interval.
 * @param end Ending value of the interval.
 * @param num Number of points to generate.
 * @param endpoint Whether the endpoint is included, default is false.
 *
 * @return Vector containing uniformly spaced values.
 *
 * @note If num == 1, the returned vector contains only start or end(if endpoint).
 */
inline std::vector<double> linspace(double start, double end, size_t num, bool endpoint) {
    if (num == 0) return {};
    if (num == 1) {
        if (endpoint) return {end};
        else return {start};
    }
    std::vector<double> points(num);
    double step;
    if (endpoint) {
        step = (end - start) / static_cast<double>(num - 1);
        for (size_t i = 0; i < num; ++i)
            points[i] = start + i * step;
    } else {
        step = (end - start) / static_cast<double>(num);
        for (size_t i = 0; i < num; ++i)
            points[i] = start + i * step;
    }
    return points;
}
/**
 * @brief Generates the frequency bins associated with a discrete Fourier transform.
 *
 * Equivalent to NumPy's `fftfreq()` and compatible with FFTW's output ordering.
 *
 * For a signal containing @p n samples with sampling interval @p d,
 * the returned frequencies are
 *
 *     f[k] = k / (n d)
 *
 * for the non-negative frequency components, followed by the
 * corresponding negative frequencies:
 *
 * Even n:
 *
 *     [0, 1, ..., n/2-1, -n/2, ..., -1] / (n d)
 *
 * Odd n:
 *
 *     [0, 1, ..., (n-1)/2, -(n-1)/2, ..., -1] / (n d)
 *
 * Example:
 *
 *     fftfreq(8, 0.1)
 *
 * returns
 *
 *     [0, 1.25, 2.5, 3.75, -5.0, -3.75, -2.5, -1.25]
 *
 * @param n Number of samples in the signal.
 * @param d Sampling interval (the inverse of the frequency unit,
 *          for example seconds or meters).
 *
 * @return Frequency bins in cycles per unit of d.
 *
 * @throws std::invalid_argument if n == 0 or d <= 0.
 *
 * @note The returned vector has the same length as the input signal.
 * @note The frequency ordering matches FFTW and NumPy conventions.
 */
inline std::vector<double> fftfreq(std::size_t n, double d)
{
    if (n == 0)
    {
        throw std::invalid_argument(
            "fftfreq: n must be greater than zero."
        );
    }

    if (d <= 0.0)
    {
        throw std::invalid_argument(
            "fftfreq: sampling interval d must be positive."
        );
    }

    std::vector<double> freq(n);

    const double scale = 1.0 / (static_cast<double>(n) * d);
    const std::size_t cutoff = (n + 1) / 2;

    for (std::size_t i = 0; i < n; ++i)
    {
        const long long k =
            (i < cutoff)
            ? static_cast<long long>(i)
            : static_cast<long long>(i) - static_cast<long long>(n);

        freq[i] = static_cast<double>(k) * scale;
    }

    return freq;
}
// RMSE and relative L2 error for complex-valued vectors
std::pair<double, double> compute_l2_error(const std::vector<std::complex<double>>& orig, const std::vector<std::complex<double>>& rec);

// 均匀网格上的数值积分工具
// 支持 std::vector<double> / std::vector<std::complex<double>> 等待积序列
// 积分方法
enum class QuadMethod {
    Rectangle,     // 左矩形法,                 O(h)
    Trapezoidal,   // 复化梯形法,               O(h^2)
    Simpson13,     // 复化 Simpson 1/3 (3点),   O(h^4)
    Simpson38,     // 复化 Simpson 3/8 (4点),   O(h^4)
    Boole,         // 复化 Boole  (5点),        O(h^6)
    NC7,           // 7点 Newton-Cotes,         O(h^8)
    PeriodicTrap,  // 周期梯形 (等权求和), 对光滑周期函数具谱精度
    Auto           // 自动选择当前 N 下可用的最高阶方法
};

// 通用复化 Newton-Cotes:
//   w 为归一化权重（未乘 dx），w.size()-1 为每个区段的区间数 m
//   要求 (N-1) % m == 0
template <typename T>
T integrate_newton_cotes(const std::vector<T>& f, double dx,
                         const std::vector<double>& w)
{
    const size_t N = f.size();
    const size_t m = w.size() - 1;
    if (N < 2) {
        throw std::invalid_argument("integrate: need at least 2 samples");
    }
    if ((N - 1) % m != 0) {
        throw std::invalid_argument(
            "integrate: Simpson/Boole 等方法要求 N-1 能被 "
            + std::to_string(m) + " 整除 (当前 N=" + std::to_string(N) + ")");
    }
    T sum{};   // double -> 0.0, complex -> (0,0)
    for (size_t b = 0; b < N - 1; b += m) {
        for (size_t j = 0; j <= m; ++j) {
            sum += w[j] * f[b + j];
        }
    }
    return dx * sum;
}


// 主入口: 对均匀网格采样序列 f (间距 dx) 积分
template <typename T>
T integrate(const std::vector<T>& f, double dx,
            QuadMethod method = QuadMethod::Auto)
{
    const size_t N = f.size();
    if (N < 2) {
        throw std::invalid_argument("integrate: need at least 2 samples");
    }
    switch (method) {

    case QuadMethod::Rectangle: {           // 左矩形
        T sum{};
        for (size_t i = 0; i + 1 < N; ++i) sum += f[i];
        return dx * sum;
    }

    case QuadMethod::Trapezoidal: {         // 复化梯形
        T sum = 0.5 * (f.front() + f.back());
        for (size_t i = 1; i + 1 < N; ++i) sum += f[i];
        return dx * sum;
    }

    case QuadMethod::PeriodicTrap: {        // 周期梯形: 等权
        T sum{};
        for (const auto& v : f) sum += v;
        return dx * sum;
    }

    // ---- 高阶 Newton-Cotes (权重已归一化) ----
    case QuadMethod::Simpson13:
        return integrate_newton_cotes<T>(f, dx, {1.0/3.0, 4.0/3.0, 1.0/3.0});
    case QuadMethod::Simpson38:
        return integrate_newton_cotes<T>(f, dx, {3.0/8.0, 9.0/8.0, 9.0/8.0, 3.0/8.0});
    case QuadMethod::Boole:
        return integrate_newton_cotes<T>(f, dx,
            {14.0/45.0, 64.0/45.0, 24.0/45.0, 64.0/45.0, 14.0/45.0});
    case QuadMethod::NC7:
        return integrate_newton_cotes<T>(f, dx,
            {41.0/140.0, 216.0/140.0, 27.0/140.0, 272.0/140.0,
             27.0/140.0, 216.0/140.0, 41.0/140.0});

    case QuadMethod::Auto:   // 从高到低, 选当前 N 可用的最高阶
        // m = 权重个数 - 1 = 每个区段的区间数
        if (N >= 7 && (N - 1) % 6 == 0) return integrate(f, dx, QuadMethod::NC7);     // 7点, m=6
        if (N >= 5 && (N - 1) % 4 == 0) return integrate(f, dx, QuadMethod::Boole);   // 5点, m=4
        if (N >= 4 && (N - 1) % 3 == 0) return integrate(f, dx, QuadMethod::Simpson38);
        if (N >= 3 && (N - 1) % 2 == 0) return integrate(f, dx, QuadMethod::Simpson13);
        return integrate(f, dx, QuadMethod::Trapezoidal);
    }
    throw std::invalid_argument("integrate: unknown QuadMethod");
}

//fft tools
/**
 * @brief Reusable one-dimensional complex FFT operator.
 *
 * Creates FFTW forward and inverse plans once and
 * reuses them for all subsequent transforms of
 * the same size.
 *
 * Forward transform:
 *
 *     X(k) = Σ x(n) exp(-i2πkn/N)
 *
 * Inverse transform:
 *
 *     x(n) = (1/N) Σ X(k) exp(+i2πkn/N)
 *
 * The inverse transform is automatically normalized
 * by 1/N.
 *
 * @note Returned references refer to internal buffers
 *       that are overwritten by the next transform.
 *
 * @warning This class is not thread-safe.
 */
class fft1d
{
private:

    size_t N_;

    std::vector<std::complex<double>> in_buffer_;

    std::vector<std::complex<double>> out_buffer_;

    fftw_plan forward_plan_;

    fftw_plan backward_plan_;

public:

    explicit fft1d(size_t N);

    ~fft1d();

    fft1d(const fft1d&) = delete;

    fft1d&
    operator=(const fft1d&) = delete;

    fft1d(fft1d&&) = delete;
    fft1d& operator=(fft1d&&) = delete;

    const std::vector<std::complex<double>>&
    fft(const std::vector<std::complex<double>>& input);

    const std::vector<std::complex<double>>&
    ifft(const std::vector<std::complex<double>>& input);
};

// Global 1D FFT interface used by the project.
using fft_op = fft1d;

// =====================================================================
// Low-pass filter tools
// =====================================================================

/**
 * @brief Available low-pass filter types.
 *
 * All filters act on the magnitude |k| of each wavenumber in k_axis
 * and attenuate high wavenumbers. The concrete transfer function of
 * each type is defined in build_lowpass_transfer().
 */
enum class LowPassType {
    Ideal,        ///< Sharply truncates |k| > k_cut.        (Gibbs ringing)
    Exponential,  ///< exp(-alpha * ( |k|/(k_cut*width) )^m).             (Very smooth)
    Gaussian,     ///< exp(-0.5*(|k|/sigma)^2).             (Smooth)
    FivePoint,    ///< Five-point cosine taper.
    Butterworth   ///< 1 / sqrt(1 + (|k|/k_cut)^(2*order)).
};

struct LowPassFilterParams {
    LowPassType type;
    double k_cut;         // cutoff wavenumber
    double width = 1.0;   // cutoff multiplier for Exponential/Gaussian/FivePoint
    double alpha = 36.0;  // parameter for Exponential filter
    double m = 36.0;      // parameter for Exponential filter
    double order = 2.0;   // filter order for Butterworth
};


/**
 * @brief Builds a real-valued low-pass transfer function H(k).
 *
 * The returned vector has the same size as @p k_axis and contains
 * the multiplicative filter weights applied to the spectrum.
 *
 * @param k_axis Wavenumber axis. Values may be negative (FFT order).
 *
 * @return Vector<double> H(k) of the same length as k_axis.
 *
 * @throws std::invalid_argument if k_axis is empty, or if k_cut,
 *         width, alpha, m, or order is not positive.
 */
std::vector<double> build_lowpass_transfer(
    const std::vector<double>& k_axis);

// Global 1D FFT object; initialized by the application.
extern std::unique_ptr<fft_op> fft_obj;
// Low-pass filter settings; read when filtering is enabled.
extern LowPassFilterParams g_filter;

#endif // VAR_OP_FUNCTION_H