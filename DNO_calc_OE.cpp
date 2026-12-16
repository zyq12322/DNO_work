#include "DNO_calc_OE.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

DNOConfig g_cfg;
DNOBuf g_buf;

// Resize all reusable buffers for N grid points and the current g_cfg.M/Mb.
// Power tables always have at least two rows so that index 1 is valid.
void DNOBuf::resize(size_t N)
{
    if (N == 0) {
        throw std::invalid_argument("DNOBuf::resize: N must be positive");
    }
    if (g_cfg.M < 0 || g_cfg.Mb < 0) {
        throw std::invalid_argument(
            "DNOBuf::resize: M and Mb must be non-negative");
    }

    auto fit = [N](DNOVec& v) { v.resize(N); };

    fit(G1); fit(G2); fit(term);
    fit(beta_hat); fit(gamma_hat);
    fit(eta_phy); fit(xi_phy); fit(beta_phy);
    fit(eta_x_hat); fit(xi_x_hat);
    fit(tmp1); fit(tmp2); fit(mul1); fit(mul2);
    fit(etax_xi); fit(G_hat);

    fit(k1e); fit(k1x); fit(k2e); fit(k2x);
    fit(k3e); fit(k3x); fit(k4e); fit(k4x);
    fit(k5e); fit(k5x); fit(k6e); fit(k6x);
    fit(k7e); fit(k7x);
    fit(eta_tmp); fit(xi_tmp);
    fit(eta_err); fit(xi_err);
    fit(k_tanh); fit(k_sech);

    // G1/G2 row tables are indexed by m0 * (M + 1) + m1.
    const size_t rows =
        (static_cast<size_t>(g_cfg.M) + 1) *
        (static_cast<size_t>(g_cfg.Mb) + 1);
    if (G1_rows.size() != rows) {
        G1_rows.assign(rows, DNOVec(N));
        G2_rows.assign(rows, DNOVec(N));
    } else {
        for (auto& row : G1_rows) row.resize(N);
        for (auto& row : G2_rows) row.resize(N);
    }

    // Number of power rows for eta, beta and k; at least two rows are kept.
    const int eo = std::max(g_cfg.M + 1, 2);
    const int bo = std::max(g_cfg.Mb + 1, 2);
    const int ko = std::max(eo, bo);

    eta_pow.resize(eo);
    beta_pow.resize(bo);
    k_pow.resize(ko);
    for (auto& row : eta_pow) row.resize(N);
    for (auto& row : beta_pow) row.resize(N);
    for (auto& row : k_pow) row.resize(N);

    fact.resize(ko);
    fact[0] = 1.0;
    for (size_t i = 1; i < fact.size(); ++i) {
        fact[i] = fact[i - 1] * static_cast<double>(i);
    }

    f_Ek.resize(N);
    f_Ep.resize(N);
    f_I.resize(N);
    f_V.resize(N);
}

// Fourier-space product out = a * b.
// With dealiasing enabled this is a zero-padded product; otherwise it is a
// plain FFT product. out may alias a or b.
void mul_hat(DNOVec& out, const DNOVec& a, const DNOVec& b)
{
    if (g_cfg.dealias) {
        (*dealiaser)(a.data(), b.data(), false, false, out.data());
    } else {
        g_buf.mul1 = fft_obj->ifft(a);
        g_buf.mul2 = fft_obj->ifft(b);
        for (size_t i = 0; i < a.size(); ++i) {
            g_buf.mul1[i] *= g_buf.mul2[i];
        }
        out = fft_obj->fft(g_buf.mul1);
    }
}

namespace {

// Element-wise helpers on Fourier coefficient vectors.
inline void zero(DNOVec& v)
{
    std::fill(v.begin(), v.end(), DNOComp(0.0, 0.0));
}

// Multiply every coefficient by a scalar.
inline void scale(DNOVec& v, double a)
{
    for (auto& z : v) z *= a;
}

// a += s * b.
inline void add_vec(DNOVec& a, const DNOVec& b, double s = 1.0)
{
    for (size_t i = 0; i < a.size(); ++i) a[i] += s * b[i];
}

// Multiply by D^p, where D = -i d/dx has multiplier k in Fourier space.
inline void mul_k(DNOVec& v, int p)
{
    const auto& kp = g_buf.k_pow[p];
    for (size_t i = 0; i < v.size(); ++i) v[i] *= kp[i];
}

// Multiply by the diagonal operator tanh(h0 * D).
inline void mul_tanh(DNOVec& v)
{
    const auto& t = g_buf.k_tanh;
    for (size_t i = 0; i < v.size(); ++i) v[i] *= t[i];
}

// Multiply by the diagonal operator sech(h0 * D).
inline void mul_sech(DNOVec& v)
{
    const auto& s = g_buf.k_sech;
    for (size_t i = 0; i < v.size(); ++i) v[i] *= s[i];
}

// Row accessors for the flattened (m0, m1) tables.
inline DNOVec& G1_row(int m0, int m1)
{
    return g_buf.G1_rows[m0 * (g_cfg.M + 1) + m1];
}

// Access the G2 row for (m0, m1).
inline DNOVec& G2_row(int m0, int m1)
{
    return g_buf.G2_rows[m0 * (g_cfg.M + 1) + m1];
}

// Precompute k^p and the diagonal factors tanh(h0*k) and sech(h0*k).
void set_k_pow()
{
    auto& b = g_buf;
    std::fill(b.k_pow[0].begin(), b.k_pow[0].end(), DNOComp(1.0, 0.0));
    for (size_t i = 0; i < g_cfg.k_axis.size(); ++i) {
        const double k = g_cfg.k_axis[i];
        b.k_pow[1][i] = k;
        b.k_tanh[i] = std::tanh(g_cfg.h0 * k);
        b.k_sech[i] = 1.0 / std::cosh(g_cfg.h0 * k);
    }
    for (int p = 2; p < static_cast<int>(b.k_pow.size()); ++p) {
        for (size_t i = 0; i < g_cfg.k_axis.size(); ++i) {
            b.k_pow[p][i] = b.k_pow[p - 1][i] * g_cfg.k_axis[i];
        }
    }
}

// Compute Fourier powers eta^p and beta^p using the current dealiasing mode.
void set_powers(const DNOVec& eta, const DNOVec& beta)
{
    auto& b = g_buf;

    std::fill(b.eta_pow[0].begin(), b.eta_pow[0].end(), DNOComp(1.0, 0.0));
    b.eta_pow[1] = eta;
    for (size_t p = 2; p < b.eta_pow.size(); ++p) {
        mul_hat(b.eta_pow[p], b.eta_pow[p - 1], eta);
    }

    std::fill(b.beta_pow[0].begin(), b.beta_pow[0].end(), DNOComp(1.0, 0.0));
    b.beta_pow[1] = beta;
    for (size_t p = 2; p < b.beta_pow.size(); ++p) {
        mul_hat(b.beta_pow[p], b.beta_pow[p - 1], beta);
    }
}

// Fill G1(0, m1) for m1 = 0..M.
//   G1(0,0) = D tanh(h0D) xi
//   For m1 >= 1:
//     D^m1 * eta^m1/m1! * D xi          (times tanh(h0D) when m1 is even)
//     - sum_{l odd}  D^l tanh(h0D) eta^l/l! G1(0, m1-l)
//     - sum_{l even} D^l eta^l/l! G1(0, m1-l)
// Odd and even sums run over 1 <= l <= m1 with the respective parity.
void G1_0_m1_2d(const DNOVec& xi)
{
    auto& b = g_buf;
    auto& term = b.term;

    auto& row0 = G1_row(0, 0);
    for (size_t i = 0; i < xi.size(); ++i) {
        row0[i] = b.k_pow[1][i] * b.k_tanh[i] * xi[i];
    }

    for (int m1 = 1; m1 <= g_cfg.M; ++m1) {
        auto& row = G1_row(0, m1);
        row = xi;
        mul_k(row, 1);
        mul_hat(row, b.eta_pow[m1]);
        scale(row, 1.0 / b.fact[m1]);
        if (m1 % 2 == 0) mul_tanh(row);
        mul_k(row, m1);

        for (int l = 1; l <= m1; l += 2) {
            term = G1_row(0, m1 - l);
            mul_hat(term, b.eta_pow[l]);
            scale(term, 1.0 / b.fact[l]);
            mul_tanh(term);
            mul_k(term, l);
            add_vec(row, term, -1.0);
        }
        for (int l = 2; l <= m1; l += 2) {
            term = G1_row(0, m1 - l);
            mul_hat(term, b.eta_pow[l]);
            scale(term, 1.0 / b.fact[l]);
            mul_k(term, l);
            add_vec(row, term, -1.0);
        }
    }
}

// Fill G2(0, m1) for m1 = 0..M.
//   G2(0,0) = sech(h0D) gamma
//   For m1 >= 1:
//     D^(m1-1) sech(h0D) eta^m1/m1! D gamma   (only for even m1)
//     - sum_{l odd} D^(l-1) sech(h0D) eta^l/l! G1(0, m1-l)
void G2_0_m1_2d(const DNOVec& gamma)
{
    auto& b = g_buf;
    auto& term = b.term;

    auto& row0 = G2_row(0, 0);
    row0 = gamma;
    mul_sech(row0);

    for (int m1 = 1; m1 <= g_cfg.M; ++m1) {
        auto& row = G2_row(0, m1);
        if (m1 % 2 == 0) {
            row = gamma;
            mul_k(row, 1);
            mul_hat(row, b.eta_pow[m1]);
            scale(row, 1.0 / b.fact[m1]);
            mul_sech(row);
            mul_k(row, m1 - 1);
        } else {
            zero(row);
        }

        for (int l = 1; l <= m1; l += 2) {
            term = G1_row(0, m1 - l);
            mul_hat(term, b.eta_pow[l]);
            scale(term, 1.0 / b.fact[l]);
            mul_sech(term);
            mul_k(term, l - 1);
            add_vec(row, term, -1.0);
        }
    }
}

// Fill G1(m0, 0) for m0 = 1..Mb:
//   G1(m0,0) = -sum_{l odd} D^l sech(h0D) beta^l/l! D G2(m0-l, 0).
void G1_m0_0_2d()
{
    auto& b = g_buf;
    auto& term = b.term;

    for (int m0 = 1; m0 <= g_cfg.Mb; ++m0) {
        auto& row = G1_row(m0, 0);
        zero(row);

        for (int l = 1; l <= m0; l += 2) {
            term = G2_row(m0 - l, 0);
            mul_k(term, 1);
            scale(term, 1.0 / b.fact[l]);
            mul_hat(term, b.beta_pow[l]);
            mul_sech(term);
            mul_k(term, l);
            add_vec(row, term, -1.0);
        }
    }
}

// Fill G2(m0, 0) for m0 = 1..Mb:
//   G2(0,0) = sech(h0D) gamma
//   G2(m0,0) = +sum_{l odd}  D^(l-1) tanh(h0D) beta^l/l! D G2(m0-l, 0)
//              -sum_{l even} D^(l-1) beta^l/l! D G2(m0-l, 0).
void G2_m0_0_2d(const DNOVec& gamma)
{
    auto& b = g_buf;
    auto& term = b.term;

    auto& row0 = G2_row(0, 0);
    row0 = gamma;
    mul_sech(row0);

    for (int m0 = 1; m0 <= g_cfg.Mb; ++m0) {
        auto& row = G2_row(m0, 0);
        zero(row);

        for (int l = 1; l <= m0; l += 2) {
            term = G2_row(m0 - l, 0);
            mul_k(term, 1);
            scale(term, 1.0 / b.fact[l]);
            mul_hat(term, b.beta_pow[l]);
            mul_tanh(term);
            mul_k(term, l - 1);
            add_vec(row, term, 1.0);
        }
        for (int l = 2; l <= m0; l += 2) {
            term = G2_row(m0 - l, 0);
            mul_k(term, 1);
            scale(term, 1.0 / b.fact[l]);
            mul_hat(term, b.beta_pow[l]);
            mul_k(term, l - 1);
            add_vec(row, term, -1.0);
        }
    }
}

// Fill G1(m0, m1) for m0 >= 1 and m1 = 1..M:
//   - sum_{l even} D^l eta^l/l! G1(m0, m1-l)
//   - sum_{l odd}  D^l tanh(h0D) eta^l/l! G1(m0, m1-l)
//   - sum_{l odd}  D^l sech(h0D) beta^l/l! D G2(m0-l, m1).
void G1_m0_m1_2d(int m0)
{
    auto& b = g_buf;
    auto& term = b.term;

    for (int m1 = 1; m1 <= g_cfg.M; ++m1) {
        auto& row = G1_row(m0, m1);
        zero(row);

        for (int l = 2; l <= m1; l += 2) {
            term = G1_row(m0, m1 - l);
            mul_hat(term, b.eta_pow[l]);
            scale(term, 1.0 / b.fact[l]);
            mul_k(term, l);
            add_vec(row, term, -1.0);
        }
        for (int l = 1; l <= m1; l += 2) {
            term = G1_row(m0, m1 - l);
            mul_hat(term, b.eta_pow[l]);
            scale(term, 1.0 / b.fact[l]);
            mul_tanh(term);
            mul_k(term, l);
            add_vec(row, term, -1.0);
        }
        for (int l = 1; l <= m0; l += 2) {
            term = G2_row(m0 - l, m1);
            mul_k(term, 1);
            scale(term, 1.0 / b.fact[l]);
            mul_hat(term, b.beta_pow[l]);
            mul_sech(term);
            mul_k(term, l);
            add_vec(row, term, -1.0);
        }
    }
}

// Fill G2(m0, m1) for m0 >= 1 and m1 = 1..M:
//   - sum_{l even} D^(l-1) beta^l/l! D G2(m0-l, m1)
//   - sum_{l odd}  D^(l-1) sech(h0D) eta^l/l! G1(m0, m1-l)
//   + sum_{l odd}  D^(l-1) tanh(h0D) beta^l/l! D G2(m0-l, m1).
void G2_m0_m1_2d(int m0)
{
    auto& b = g_buf;
    auto& term = b.term;

    for (int m1 = 1; m1 <= g_cfg.M; ++m1) {
        auto& row = G2_row(m0, m1);
        zero(row);

        for (int l = 2; l <= m0; l += 2) {
            term = G2_row(m0 - l, m1);
            mul_k(term, 1);
            scale(term, 1.0 / b.fact[l]);
            mul_hat(term, b.beta_pow[l]);
            mul_k(term, l - 1);
            add_vec(row, term, -1.0);
        }
        for (int l = 1; l <= m1; l += 2) {
            term = G1_row(m0, m1 - l);
            mul_hat(term, b.eta_pow[l]);
            scale(term, 1.0 / b.fact[l]);
            mul_sech(term);
            mul_k(term, l - 1);
            add_vec(row, term, -1.0);
        }
        for (int l = 1; l <= m0; l += 2) {
            term = G2_row(m0 - l, m1);
            mul_k(term, 1);
            scale(term, 1.0 / b.fact[l]);
            mul_hat(term, b.beta_pow[l]);
            mul_tanh(term);
            mul_k(term, l - 1);
            add_vec(row, term, 1.0);
        }
    }
}

// Build all G1 rows from xi and sum them into g_buf.G1.
// The G1 recurrence also uses G2 rows evaluated with xi, so the G2 table is
// first built from xi. Only G1_rows are summed here.
void G1_2d(const DNOVec& xi)
{
    G1_0_m1_2d(xi);
    G2_m0_0_2d(xi);
    G2_0_m1_2d(xi);
    G1_m0_0_2d();

    for (int m0 = 1; m0 <= g_cfg.Mb; ++m0) {
        G1_m0_m1_2d(m0);
        G2_m0_m1_2d(m0);
    }

    zero(g_buf.G1);
    for (const auto& row : g_buf.G1_rows) {
        add_vec(g_buf.G1, row);
    }
}

// Build all G2 rows from gamma and sum them into g_buf.G2.
// G1 rows are also rebuilt as intermediate terms required by the recurrence.
void G2_2d(const DNOVec& gamma)
{
    G1_0_m1_2d(gamma);
    G2_m0_0_2d(gamma);
    G2_0_m1_2d(gamma);
    G1_m0_0_2d();

    for (int m0 = 1; m0 <= g_cfg.Mb; ++m0) {
        G1_m0_m1_2d(m0);
        G2_m0_m1_2d(m0);
    }

    zero(g_buf.G2);
    for (const auto& row : g_buf.G2_rows) {
        add_vec(g_buf.G2, row);
    }
}

} // namespace

// Validate the inputs, resize the global buffers and rebuild all spectral
// power tables for the current eta, beta and g_cfg.
void init_DNO_workspace_2d(const DNOVec& eta_hat, const DNOVec& beta_hat)
{
    if (!fft_obj || !dealiaser) {
        throw std::runtime_error(
            "init_DNO_workspace_2d: fft_obj or dealiaser is not initialized");
    }
    if (eta_hat.empty() || eta_hat.size() != beta_hat.size()) {
        throw std::invalid_argument(
            "init_DNO_workspace_2d: eta/beta size mismatch or empty");
    }
    if (g_cfg.k_axis.size() != eta_hat.size()) {
        throw std::runtime_error(
            "init_DNO_workspace_2d: k_axis size mismatch");
    }
    if (g_cfg.M < 0 || g_cfg.Mb < 0) {
        throw std::invalid_argument(
            "init_DNO_workspace_2d: M and Mb must be non-negative");
    }

    g_buf.resize(eta_hat.size());
    set_k_pow();
    set_powers(eta_hat, beta_hat);
}

// Evaluate d eta/dt = G(beta, eta)[xi, gamma] = sum(G1_rows) + sum(G2_rows).
// The workspace must have been initialized with init_DNO_workspace_2d().
void partial_eta_partial_t_2d(
    double t,
    const DNOVec& xi_hat,
    const DNOVec& gamma_hat,
    DNOVec& eta_t_hat)
{
    if (xi_hat.empty() || xi_hat.size() != gamma_hat.size()) {
        throw std::invalid_argument(
            "partial_eta_partial_t_2d: xi/gamma size mismatch or empty");
    }
    if (g_buf.G1.size() != xi_hat.size() || g_buf.G1_rows.empty()) {
        throw std::runtime_error(
            "partial_eta_partial_t_2d: workspace not initialized");
    }

    G1_2d(xi_hat);
    DNOVec G1_xi_linear = G1_row(0, 0);
    G2_2d(gamma_hat);
    DNOVec G2_gamma_linear = G2_row(0, 0);

    eta_t_hat.resize(xi_hat.size());
    if (g_cfg.Ta > 0) {
        double ramp =  1.0 - std::exp( - std::pow((t-g_cfg.t0) / g_cfg.Ta, g_cfg.adj_order) ) ;
        for (size_t i = 0; i < xi_hat.size(); ++i) {
            eta_t_hat[i] = G1_xi_linear[i] + (g_buf.G1[i]-G1_xi_linear[i]) * ramp
             + G2_gamma_linear[i] + (g_buf.G2[i]-G2_gamma_linear[i]) * ramp;
        }
    }
    else {
        for (size_t i = 0; i < xi_hat.size(); ++i) {
            eta_t_hat[i] = g_buf.G1[i] + g_buf.G2[i];
        }
    }
}

// Evaluate d xi/dt using the provided G = d eta/dt. Nonlinear products are
// formed through mul_hat and are dealiased when g_cfg.dealias is true.
void partial_xi_partial_t_2d(
    double t,
    const DNOVec& xi_hat,
    const DNOVec& G_hat,
    DNOVec& xi_t_hat)
{
    if (!fft_obj || !dealiaser) {
        throw std::runtime_error(
            "partial_xi_partial_t_2d: fft_obj or dealiaser is not initialized");
    }
    if (xi_hat.empty() || xi_hat.size() != G_hat.size()) {
        throw std::invalid_argument(
            "partial_xi_partial_t_2d: xi/G size mismatch or empty");
    }
    if (g_buf.eta_pow.size() < 2 || g_buf.eta_pow[1].size() != xi_hat.size()) {
        throw std::runtime_error(
            "partial_xi_partial_t_2d: workspace not initialized");
    }

    auto& b = g_buf;

    b.eta_phy = fft_obj->ifft(b.eta_pow[1]);
    for (size_t i = 0; i < xi_hat.size(); ++i) {
        const double k = g_cfg.k_axis[i];
        b.eta_x_hat[i] = ImUnit * k * b.eta_pow[1][i];
        b.xi_x_hat[i] = ImUnit * k * xi_hat[i];
    }

    mul_hat(b.tmp1, b.xi_x_hat, b.xi_x_hat);
    mul_hat(b.tmp2, G_hat, G_hat);
    for (size_t i = 0; i < xi_hat.size(); ++i) {
        b.tmp1[i] -= b.tmp2[i];
    }

    mul_hat(b.etax_xi, b.eta_x_hat, b.xi_x_hat);
    mul_hat(b.etax_xi, b.etax_xi, G_hat);
    for (size_t i = 0; i < xi_hat.size(); ++i) {
        b.tmp1[i] -= 2.0 * b.etax_xi[i];
    }

    mul_hat(b.tmp2, b.eta_x_hat, b.eta_x_hat);

    b.tmp1 = fft_obj->ifft(b.tmp1);
    b.tmp2 = fft_obj->ifft(b.tmp2);

    if (g_cfg.Ta > 0) {
        double ramp =  1.0 - std::exp( - std::pow((t-g_cfg.t0) / g_cfg.Ta, g_cfg.adj_order) ) ;
        for (size_t i = 0; i < xi_hat.size(); ++i) {
            b.tmp1[i] = -g_cfg.g * b.eta_phy[i]
                    - ramp * 0.5 * b.tmp1[i] / (1.0 + b.tmp2[i]);
        }
    }
    else {
        for (size_t i = 0; i < xi_hat.size(); ++i) {
            b.tmp1[i] = -g_cfg.g * b.eta_phy[i]
                    - 0.5 * b.tmp1[i] / (1.0 + b.tmp2[i]);
        }
    }
    xi_t_hat = fft_obj->fft(b.tmp1);
}
