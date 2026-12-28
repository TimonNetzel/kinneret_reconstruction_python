// Gelerntes Vorwissen des Taxon-Modells (docs/taxa_gelernt.md, Gl. 4): Klimawerte c, Gewichte w und Ortsabweichung Sigma aus
// modernen Pollenproben mit bekanntem Klima, Sampler NUTS (Hoffman & Gelman 2014; multinomiale Auswahl nach Betancourt 2017).
//
// Parameter q (alle auf der ganzen reellen Achse):
//   u_kj        c_kj = lo_kj + (hi_kj - lo_kj) * logistic(u_kj)      (Kasten der Karte)
//   z_k         w = exp(z) / Summe, exp(z_k) ~ Gamma(alpha, 1)       (ergibt Dir(alpha, ..., alpha))
//   log s_T, log s_P, atanh r                                        (Sigma)
//   log alpha   nur wenn alpha mitgeschaetzt wird
#pragma once

#include <array>

#include "kernel.hpp"

namespace kr {

// Funktionen fuer AVX2/AVX-512 zusaetzlich uebersetzen. Ohne FMA und mit fester Zahl von Teilsummen ist das Ergebnis ueberall bitgleich.
#if defined(__GNUC__) && defined(__x86_64__) && defined(__linux__)
#define KR_SCHNELL __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define KR_SCHNELL
#endif

constexpr size_t BLOCK = 32, BAHNEN = 8;  // Proben je Block, Teilsummen

#if defined(__GNUC__)
#define KR_RESTRICT __restrict__
typedef double Bahnen __attribute__((vector_size(BAHNEN * sizeof(double)), aligned(sizeof(double)), may_alias));
#else
#define KR_RESTRICT __restrict
struct Bahnen {
    double v[BAHNEN];
    Bahnen& operator+=(const Bahnen& o) {
        for (size_t b = 0; b < BAHNEN; ++b) v[b] += o.v[b];
        return *this;
    }
    Bahnen operator*(const Bahnen& o) const {
        Bahnen r;
        for (size_t b = 0; b < BAHNEN; ++b) r.v[b] = v[b] * o.v[b];
        return r;
    }
    double operator[](size_t b) const { return v[b]; }
};
#endif

KR_SCHNELL inline void block_vor(const double* KR_RESTRICT a, double w, double wt, double wp, double* KR_RESTRICT s, double* KR_RESTRICT t,
                                 double* KR_RESTRICT p) {
    for (size_t i = 0; i < BLOCK; ++i) {
        s[i] += a[i] * w;
        t[i] += a[i] * wt;
        p[i] += a[i] * wp;
    }
}

KR_SCHNELL inline void block_rueck(const double* a, const double* dt, const double* dp, const double* dx, double* h) {
    Bahnen x = {}, y = {}, z = {};
    for (size_t i = 0; i < BLOCK; i += BAHNEN) {
        const Bahnen& v = *reinterpret_cast<const Bahnen*>(a + i);
        x += v * *reinterpret_cast<const Bahnen*>(dt + i);
        y += v * *reinterpret_cast<const Bahnen*>(dp + i);
        z += v * *reinterpret_cast<const Bahnen*>(dx + i);
    }
    for (size_t b = 0; b < BAHNEN; ++b) {
        h[0] += x[b];
        h[1] += y[b];
        h[2] += z[b];
    }
}

struct Lernmodell {
    size_t n = 0, K = 0;
    // duenn besetzte Pollenanteile je Probe (CSR), Klima (n x 2) und Gewicht g der Proben
    vector<int64_t> start, spalte;
    vector<double> anteil, klima, g;
    TaxaTf tf;
    double lambda = 1.0;      // Staerke der Karten: L_k^lambda
    vector<double> lo, hi;    // K x 2: Kasten in T und P
    double alpha = 0.0;       // > 0: fest; sonst log(alpha) ~ N(alpha_mu, alpha_sd^2)
    double alpha_mu = 0.0, alpha_sd = 1.0;
    double sd_t = 5.0, sd_p = 500.0;  // Halbnormal-Priors der Ortsabweichung

    // Anteile dicht in Bloecken von Proben; je Block nur die Typen, die darin vorkommen: (Typ, Anfang in dicht)
    vector<double> dicht;
    vector<vector<std::pair<size_t, size_t>>> bloecke;

    void packe() {
        dicht.clear();
        bloecke.assign((n + BLOCK - 1) / BLOCK, {});
        for (size_t b = 0; b < bloecke.size(); ++b) {
            vector<int64_t> ort(K, -1);
            for (size_t i = b * BLOCK; i < std::min(n, (b + 1) * BLOCK); ++i)
                for (int64_t j = start[i]; j < start[i + 1]; ++j) {
                    int64_t& o = ort[spalte[j]];
                    if (o < 0) {
                        o = static_cast<int64_t>(dicht.size());
                        bloecke[b].emplace_back(static_cast<size_t>(spalte[j]), dicht.size());
                        dicht.resize(dicht.size() + BLOCK, 0.0);
                    }
                    dicht[o + i - b * BLOCK] += anteil[j];
                }
        }
    }

    bool schaetze_alpha() const { return !(alpha > 0.0); }
    size_t dim() const { return 3 * K + 3 + (schaetze_alpha() ? 1 : 0); }

    void check() const {
        bool ok = n > 0 && K > 1 && start.size() == n + 1 && spalte.size() == anteil.size() && klima.size() == 2 * n && g.size() == n &&
                  start[0] == 0 && start[n] == static_cast<int64_t>(anteil.size()) && lo.size() == 2 * K && hi.size() == 2 * K &&
                  tf.n_t > 1 && tf.n_p > 1 && tf.log_l.size() == K * tf.n_t * tf.n_p && lambda >= 0 && sd_t > 0 && sd_p > 0 && alpha_sd > 0;
        for (size_t i = 0; ok && i < n; ++i) ok = start[i] < start[i + 1] && g[i] > 0;  // jede Probe braucht mindestens einen Typ
        for (size_t j = 0; ok && j < spalte.size(); ++j) ok = spalte[j] >= 0 && spalte[j] < static_cast<int64_t>(K) && anteil[j] > 0;
        for (size_t j = 0; ok && j < 2 * K; ++j) ok = lo[j] < hi[j];
        if (!ok) throw std::invalid_argument("inkonsistente Daten fuer das gelernte Vorwissen");
    }

    // Digamma fuer x > 0 (Rekursion und asymptotische Reihe)
    static double digamma(double x) {
        double r = 0.0;
        for (; x < 10.0; x += 1.0) r -= 1.0 / x;
        const double f = 1.0 / (x * x);
        return r + std::log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f / 132))));
    }

    // Umrechnung in w (K), c (K x 2) und (s_T, s_P, r, alpha)
    void deute(const vector<double>& q, vector<double>& w, vector<double>& c, std::array<double, 4>& s) const {
        w.resize(K);
        c.resize(2 * K);
        double m = NEG_INF, sum = 0.0;
        for (size_t k = 0; k < K; ++k) m = std::max(m, q[2 * K + k]);
        for (size_t k = 0; k < K; ++k) sum += w[k] = std::exp(q[2 * K + k] - m);
        for (double& v : w) v /= sum;
        for (size_t j = 0; j < 2 * K; ++j) c[j] = lo[j] + (hi[j] - lo[j]) / (1.0 + std::exp(-q[j]));
        s = {std::exp(q[3 * K]), std::exp(q[3 * K + 1]), std::tanh(q[3 * K + 2]), schaetze_alpha() ? std::exp(q[3 * K + 3]) : alpha};
    }

    // Log-Dichte von q (ohne Konstanten) samt Gradient
    double log_dichte(const vector<double>& q, vector<double>& grad) const {
        thread_local vector<double> w, c, dc;
        std::array<double, 4> s;
        deute(q, w, c, s);
        grad.assign(dim(), 0.0);
        dc.assign(2 * K, 0.0);
        const double st = s[0], sp = s[1], r = s[2], a = s[3], v = 1.0 - r * r;
        if (!(v > 0) || !std::isfinite(st) || !std::isfinite(sp) || !(st > 0) || !(sp > 0) || !(a > 0) || !std::isfinite(a)) return NEG_INF;
        double lp = 0.0, sg = 0.0, q_tt = 0.0, q_pp = 0.0, q_tp = 0.0;
        double* gz = &grad[2 * K];
        // Vorab w, w c_T, w c_P je Typ; Summen von Anteil mal Ableitung je Typ werden erst am Ende mit w und c verrechnet
        thread_local vector<double> f, acc;
        f.resize(4 * K);
        acc.assign(4 * K, 0.0);
        for (size_t k = 0; k < K; ++k) {
            f[4 * k] = w[k];
            f[4 * k + 1] = w[k] * c[2 * k];
            f[4 * k + 2] = w[k] * c[2 * k + 1];
        }
        double* ac = acc.data();
        for (size_t b = 0; b < bloecke.size(); ++b) {
            double sum[BLOCK] = {}, xt[BLOCK] = {}, xp[BLOCK] = {}, dt[BLOCK] = {}, dp[BLOCK] = {}, dx[BLOCK] = {};
            for (const auto& e : bloecke[b]) {
                const double* h = &f[4 * e.first];
                block_vor(&dicht[e.second], h[0], h[1], h[2], sum, xt, xp);
            }
            const size_t m = std::min(BLOCK, n - b * BLOCK);
            for (size_t l = 0; l < m; ++l) {
                const size_t i = b * BLOCK + l;
                if (!(sum[l] > 0.0)) return NEG_INF;
                const double is = 1.0 / sum[l], x = xt[l] * is, y = xp[l] * is, gi = g[i];
                const double et = (klima[2 * i] - x) / st, ep = (klima[2 * i + 1] - y) / sp;
                sg += gi;
                q_tt += gi * et * et;
                q_pp += gi * ep * ep;
                q_tp += gi * et * ep;
                dt[l] = gi * (et - r * ep) / (v * st) * is;  // Ableitung nach x
                dp[l] = gi * (ep - r * et) / (v * sp) * is;
                dx[l] = dt[l] * x + dp[l] * y;
            }
            for (const auto& e : bloecke[b]) block_rueck(&dicht[e.second], dt, dp, dx, ac + 4 * e.first);
        }
        for (size_t k = 0; k < K; ++k) {
            const double *h = ac + 4 * k, ct = c[2 * k], cp = c[2 * k + 1];
            dc[2 * k] = w[k] * h[0];
            dc[2 * k + 1] = w[k] * h[1];
            gz[k] = w[k] * (h[0] * ct + h[1] * cp - h[2]);
        }
        const double quad = (q_tt - 2 * r * q_tp + q_pp) / v;
        lp += -sg * (std::log(st) + std::log(sp) + 0.5 * std::log(v)) - 0.5 * quad;
        double* gs = &grad[3 * K];
        gs[0] = -sg + (q_tt - r * q_tp) / v;
        gs[1] = -sg + (q_pp - r * q_tp) / v;
        gs[2] = sg * r + q_tp - r * quad;  // d/d atanh(r) = (1 - r^2) d/dr
        // Prior Sigma mit Jacobi-Termen
        lp += -0.5 * (st / sd_t) * (st / sd_t) - 0.5 * (sp / sd_p) * (sp / sd_p) + q[3 * K] + q[3 * K + 1] + std::log(v);
        gs[0] += 1.0 - (st / sd_t) * (st / sd_t);
        gs[1] += 1.0 - (sp / sd_p) * (sp / sd_p);
        gs[2] -= 2.0 * r;
        // Karten und Kasten
        for (size_t k = 0; k < K; ++k) {
            double lt, lpn;
            lp += lambda * karte(c[2 * k], c[2 * k + 1], k, lt, lpn);
            dc[2 * k] += lambda * lt;
            dc[2 * k + 1] += lambda * lpn;
        }
        for (size_t j = 0; j < 2 * K; ++j) {
            const double b = std::fabs(q[j]), f = 1.0 / (1.0 + std::exp(-q[j]));
            lp += -b - 2.0 * std::log1p(std::exp(-b));  // log f (1 - f)
            grad[j] = dc[j] * (hi[j] - lo[j]) * f * (1.0 - f) + 1.0 - 2.0 * f;
        }
        // Gewichte
        const double lga = std::lgamma(a);
        double sz = 0.0;
        for (size_t k = 0; k < K; ++k) {
            const double z = q[2 * K + k], y = std::exp(z);
            sz += z;
            lp += a * z - y - lga;
            gz[k] += a - y;
        }
        if (schaetze_alpha()) {
            const double t = (q[3 * K + 3] - alpha_mu) / alpha_sd;
            lp -= 0.5 * t * t;
            grad[3 * K + 3] = a * (sz - static_cast<double>(K) * digamma(a)) - t / alpha_sd;
        }
        return std::isfinite(lp) ? lp : NEG_INF;
    }

    // Zwischenschritt bei festen w und c wie in kernel.hpp: alpha per MH aus p(alpha | w), die Skala S = Summe(exp z) ist dabei integriert,
    // danach S exakt aus Gamma(K alpha, 1). Laesst die Zielverteilung unveraendert.
    void zwischenschritt(vector<double>& q, Rng& rng) const {
        double lse = NEG_INF, m = NEG_INF, summe = 0.0, sum_log_w = 0.0;
        for (size_t k = 0; k < K; ++k) m = std::max(m, q[2 * K + k]);
        for (size_t k = 0; k < K; ++k) summe += std::exp(q[2 * K + k] - m);
        lse = m + std::log(summe);
        for (size_t k = 0; k < K; ++k) sum_log_w += q[2 * K + k] - lse;
        double a = alpha;
        if (schaetze_alpha()) {
            auto log_p = [&](double la) {
                const double x = std::exp(la), t = (la - alpha_mu) / alpha_sd;
                return std::lgamma(K * x) - K * std::lgamma(x) + (x - 1.0) * sum_log_w - 0.5 * t * t;
            };
            double& la = q[3 * K + 3];
            double lp = log_p(la);
            for (int i = 0; i < 20; ++i) {
                const double neu = la + 0.4 * rng.normal(), ln = log_p(neu);
                if (std::log(rng.uniform()) < ln - lp) {
                    la = neu;
                    lp = ln;
                }
            }
            a = std::exp(la);
        }
        const double ls = rng.log_gamma(K * a) - lse;
        for (size_t k = 0; k < K; ++k) q[2 * K + k] += ls;
        // Grosse Spruenge einzelner, zufaellig gewaehlter Gewichte: aus dem Prior oder als weiter Random Walk. Hilft bei Gewichten nahe 0,
        // deren Verteilung einen langen Auslaeufer hat.
        thread_local vector<double> grad;
        double lp = log_dichte(q, grad);
        for (int i = 0; i < 8; ++i) {
            const size_t k = std::min(K - 1, static_cast<size_t>(rng.uniform() * K));
            double& z = q[2 * K + k];
            const double alt = z;
            double korr = 0.0;
            if (rng.uniform() < 0.5) {
                z = rng.log_gamma(a);
                korr = (a * alt - std::exp(alt)) - (a * z - std::exp(z));
            } else {
                z = alt + 1.5 * rng.normal();
            }
            const double ln = log_dichte(q, grad);
            if (std::log(rng.uniform()) < ln - lp + korr) lp = ln;
            else z = alt;
        }
    }

    // bilineares log L_k mit Ableitungen nach T und P
    double karte(double t, double p, size_t k, double& d_t, double& d_p) const {
        const double x = std::min(std::max((t - tf.t0) / tf.dt, 0.0), static_cast<double>(tf.n_t - 1));
        const double y = std::min(std::max((p - tf.p0) / tf.dp, 0.0), static_cast<double>(tf.n_p - 1));
        const size_t i = std::min(static_cast<size_t>(x), tf.n_t - 2), j = std::min(static_cast<size_t>(y), tf.n_p - 2);
        const double fx = x - i, fy = y - j, *g0 = &tf.log_l[(k * tf.n_p + j) * tf.n_t + i], *g1 = g0 + tf.n_t;
        d_t = ((1 - fy) * (g0[1] - g0[0]) + fy * (g1[1] - g1[0])) / tf.dt;
        d_p = ((1 - fx) * (g1[0] - g0[0]) + fx * (g1[1] - g0[1])) / tf.dp;
        return (1 - fy) * ((1 - fx) * g0[0] + fx * g0[1]) + fy * ((1 - fx) * g1[0] + fx * g1[1]);
    }
};

struct NutsErgebnis {
    vector<double> q, log_dichte;  // n_keep x dim, n_keep
    int64_t divergent = 0, max_tiefe = 0, gradienten = 0;
    double schritt = 0.0, akzeptanz = 0.0;
};

// NUTS mit voller Massenmatrix (Inverse = geschaetzte Kovarianz, Nebendiagonalen bei wenigen Stichproben gedaempft); Schrittweite und
// Masse werden nur in den ersten n_warm Schritten angepasst
template <typename M>
class Nuts {
public:
    Nuts(const M& m, uint64_t seed, double ziel, int tiefe) : m_(m), rng_(seed), ziel_(ziel), tiefe_(tiefe), d_(m.dim()), inv_(d_ * d_, 0.0), chol_(d_ * d_, 0.0), v_(d_) {
        for (size_t j = 0; j < d_; ++j) inv_[j * d_ + j] = chol_[j * d_ + j] = 1.0;
    }

    NutsErgebnis lauf(vector<double> q, int64_t n_warm, int64_t n_keep) {
        NutsErgebnis out;
        Punkt z;
        z.q = std::move(q);
        z.lp = m_.log_dichte(z.q, z.g);
        if (!std::isfinite(z.lp)) throw std::invalid_argument("ungueltiger Startwert");
        z.p.assign(d_, 0.0);
        eps_ = 0.1;
        erste_schrittweite(z);
        starte_anpassung();
        // Fenster wie in Stan: 15 % Schrittweite, dann verdoppelte Fenster fuer die Masse, 25 % Schrittweite (Stan: weniger)
        const int64_t anfang = std::max<int64_t>(n_warm * 15 / 100, 10), ende = n_warm - std::max<int64_t>(n_warm / 4, 10);
        int64_t fenster = 25, naechstes = anfang + fenster;
        if (naechstes + 2 * fenster > ende) naechstes = ende;
        vector<double> mw(d_, 0.0), qs(d_ * d_, 0.0), e1(d_);
        int64_t nf = 0;
        double akz = 0.0;
        for (int64_t it = 0; it < n_warm + n_keep; ++it) {
            const double a = schritt(z, out, it >= n_warm);
            m_.zwischenschritt(z.q, rng_);
            z.lp = m_.log_dichte(z.q, z.g);
            if (it < n_warm) {
                passe_schrittweite_an(a);
                if (it >= anfang && it < ende) {
                    ++nf;
                    for (size_t j = 0; j < d_; ++j) {
                        e1[j] = z.q[j] - mw[j];
                        mw[j] += e1[j] / nf;
                    }
                    for (size_t j = 0; j < d_; ++j)
                        for (size_t i = 0; i < d_; ++i) qs[j * d_ + i] += e1[j] * e1[i] * (nf - 1.0) / nf;
                    if (it + 1 == naechstes && nf > 5) {
                        const double f = static_cast<double>(nf);
                        const double kor = f > 2.0 * d_ ? f / (f + 5.0) : f / (f + d_);  // Daempfung nur, solange die Kovarianz schlecht bestimmt ist
                        for (size_t j = 0; j < d_; ++j)
                            for (size_t i = 0; i < d_; ++i)
                                inv_[j * d_ + i] = f / (f + 5.0) * qs[j * d_ + i] / (f - 1.0) * (i == j ? 1.0 : kor) +
                                                   (i == j ? 1e-3 * 5.0 / (f + 5.0) : 0.0);
                        zerlege();
                        std::fill(mw.begin(), mw.end(), 0.0);
                        std::fill(qs.begin(), qs.end(), 0.0);
                        nf = 0;
                        fenster *= 2;
                        naechstes = it + 1 + fenster;
                        if (naechstes + 2 * fenster > ende) naechstes = ende;
                        erste_schrittweite(z);
                        starte_anpassung();
                    }
                }
                if (it + 1 == n_warm) eps_ = std::exp(log_eps_mittel_);
            } else {
                akz += a;
                out.q.insert(out.q.end(), z.q.begin(), z.q.end());
                out.log_dichte.push_back(z.lp);
            }
        }
        out.schritt = eps_;
        out.akzeptanz = n_keep ? akz / n_keep : 0.0;
        out.gradienten = gradienten_;
        return out;
    }

private:
    struct Punkt {
        vector<double> q, p, g;
        double lp = 0.0;
    };
    struct Baum {
        Punkt links, rechts;
        vector<double> probe_q, probe_g, rho;
        double probe_lp = 0.0, log_w = NEG_INF, summe_a = 0.0;
        int64_t n_a = 0;
        bool gut = true, divergent = false;
    };

    // v_ = Kovarianz mal p
    void tempo(const vector<double>& p) const {
        std::fill(v_.begin(), v_.end(), 0.0);
        for (size_t j = 0; j < d_; ++j) {
            const double f = p[j], *z = &inv_[j * d_];
            for (size_t i = 0; i < d_; ++i) v_[i] += f * z[i];
        }
    }
    static double skalar(const vector<double>& a, const vector<double>& b) {
        double s = 0.0;
        for (size_t j = 0; j < a.size(); ++j) s += a[j] * b[j];
        return s;
    }
    // Cholesky-Zerlegung inv_ = L L'
    void zerlege() {
        for (size_t j = 0; j < d_; ++j)
            for (size_t i = j; i < d_; ++i) {
                double s = inv_[i * d_ + j];
                for (size_t k = 0; k < j; ++k) s -= chol_[i * d_ + k] * chol_[j * d_ + k];
                if (i == j) {
                    if (!(s > 0.0)) throw std::runtime_error("Massenmatrix nicht positiv definit");
                    chol_[j * d_ + j] = std::sqrt(s);
                } else {
                    chol_[i * d_ + j] = s / chol_[j * d_ + j];
                }
            }
    }
    double hamilton(const Punkt& z) const {
        tempo(z.p);
        return z.lp - 0.5 * skalar(z.p, v_);
    }
    void leapfrog(Punkt& z, double e) {
        for (size_t j = 0; j < d_; ++j) z.p[j] += 0.5 * e * z.g[j];
        tempo(z.p);
        for (size_t j = 0; j < d_; ++j) z.q[j] += e * v_[j];
        z.lp = m_.log_dichte(z.q, z.g);
        ++gradienten_;
        if (std::isfinite(z.lp))
            for (size_t j = 0; j < d_; ++j) z.p[j] += 0.5 * e * z.g[j];
    }
    void ziehe_impuls(Punkt& z) {
        // p ~ N(0, inv_^-1): L' p = Standardnormal
        for (size_t j = 0; j < d_; ++j) z.p[j] = rng_.normal();
        for (size_t j = d_; j-- > 0;) {
            for (size_t i = j + 1; i < d_; ++i) z.p[j] -= chol_[i * d_ + j] * z.p[i];
            z.p[j] /= chol_[j * d_ + j];
        }
    }
    static double log_add(double a, double b) {
        const double m = std::max(a, b);
        return std::isfinite(m) ? m + std::log1p(std::exp(std::min(a, b) - m)) : m;
    }
    // verallgemeinertes Umkehrkriterium: rho zeigt noch in Richtung beider Enden
    bool weiter(const vector<double>& rho, const vector<double>& pl, const vector<double>& pr) const {
        tempo(rho);
        return skalar(v_, pl) > 0.0 && skalar(v_, pr) > 0.0;
    }
    // verbindet zwei Teilbaeume (a links von b); fair = true: gleichmaessige, sonst zum neuen Baum verschobene Auswahl
    void verbinde(Baum& a, Baum&& b, bool b_ist_neu, bool fair) {
        const double lw = log_add(a.log_w, b.log_w);
        const Baum& neu = b_ist_neu ? b : a;
        const double alt_w = b_ist_neu ? a.log_w : b.log_w;
        const bool nimm = std::log(rng_.uniform()) < neu.log_w - (fair ? lw : alt_w);
        if (nimm == b_ist_neu) {
            a.probe_q = std::move(b.probe_q);
            a.probe_g = std::move(b.probe_g);
            a.probe_lp = b.probe_lp;
        }
        vector<double> rho(d_), rl(d_), rr(d_);
        for (size_t j = 0; j < d_; ++j) {
            rho[j] = a.rho[j] + b.rho[j];
            rl[j] = a.rho[j] + b.links.p[j];   // Zusatzpruefungen ueber die Naht (wie Stan)
            rr[j] = b.rho[j] + a.rechts.p[j];
        }
        a.gut = a.gut && b.gut && weiter(rho, a.links.p, b.rechts.p) && weiter(rl, a.links.p, b.links.p) && weiter(rr, a.rechts.p, b.rechts.p);
        a.rechts = std::move(b.rechts);
        a.rho = std::move(rho);
        a.log_w = lw;
        a.summe_a += b.summe_a;
        a.n_a += b.n_a;
        a.divergent = a.divergent || b.divergent;
    }
    Baum baue(const Punkt& von, int tiefe, double e, double h0) {
        if (tiefe == 0) {
            Baum b;
            b.links = von;
            leapfrog(b.links, e);
            const double dh = std::isfinite(b.links.lp) ? hamilton(b.links) - h0 : NEG_INF;
            b.rechts = b.links;
            b.probe_q = b.links.q;
            b.probe_g = b.links.g;
            b.probe_lp = b.links.lp;
            b.rho = b.links.p;
            b.log_w = std::isnan(dh) ? NEG_INF : dh;
            b.summe_a = std::isnan(dh) ? 0.0 : std::exp(std::min(0.0, dh));
            b.n_a = 1;
            b.divergent = !(dh > -1000.0);
            b.gut = !b.divergent;
            return b;
        }
        Baum a = baue(von, tiefe - 1, e, h0);
        if (!a.gut) return a;
        Baum b = baue(e > 0 ? a.rechts : a.links, tiefe - 1, e, h0);
        if (e > 0) {
            verbinde(a, std::move(b), true, true);
            return a;
        }
        verbinde(b, std::move(a), false, true);
        return b;
    }
    double schritt(Punkt& z, NutsErgebnis& out, bool zaehle) {
        ziehe_impuls(z);
        const double h0 = hamilton(z);
        Baum t;
        t.links = t.rechts = z;
        t.probe_q = z.q;
        t.probe_g = z.g;
        t.probe_lp = z.lp;
        t.rho = z.p;
        t.log_w = 0.0;
        int k = 0;
        for (; k < tiefe_ && t.gut; ++k) {
            const bool vor = rng_.uniform() < 0.5;
            Baum neu = baue(vor ? t.rechts : t.links, k, vor ? eps_ : -eps_, h0);
            if (!neu.gut) {  // unvollstaendiger Teilbaum: verwerfen
                t.summe_a += neu.summe_a;
                t.n_a += neu.n_a;
                t.divergent = neu.divergent;
                break;
            }
            if (vor) {
                verbinde(t, std::move(neu), true, false);
            } else {
                verbinde(neu, std::move(t), false, false);
                t = std::move(neu);
            }
        }
        if (zaehle) {
            out.divergent += t.divergent;
            out.max_tiefe += k == tiefe_;
        }
        z.q = std::move(t.probe_q);
        z.g = std::move(t.probe_g);
        z.lp = t.probe_lp;
        return t.n_a ? t.summe_a / static_cast<double>(t.n_a) : 0.0;
    }
    void erste_schrittweite(const Punkt& z0) {
        for (int richtung = 0, i = 0; i < 50; ++i) {
            Punkt z = z0;
            ziehe_impuls(z);
            const double h0 = hamilton(z);
            leapfrog(z, eps_);
            const double dh = std::isfinite(z.lp) ? hamilton(z) - h0 : NEG_INF;
            const int r = dh > std::log(0.8) ? 1 : -1;
            if (richtung == 0) richtung = r;
            if (r != richtung) break;
            eps_ *= r > 0 ? 2.0 : 0.5;
        }
    }
    void starte_anpassung() {
        mu_ = std::log(10.0 * eps_);
        h_ = 0.0;
        log_eps_mittel_ = 0.0;
        t_ = 0;
    }
    void passe_schrittweite_an(double a) {
        ++t_;
        const double eta = 1.0 / (t_ + 10.0);
        h_ = (1.0 - eta) * h_ + eta * (ziel_ - a);
        const double le = mu_ - std::sqrt(static_cast<double>(t_)) / 0.05 * h_, f = std::pow(static_cast<double>(t_), -0.75);
        log_eps_mittel_ = f * le + (1.0 - f) * log_eps_mittel_;
        eps_ = std::exp(le);
    }

    const M& m_;
    Rng rng_;
    double ziel_;
    int tiefe_;
    size_t d_;
    vector<double> inv_, chol_;  // inverse Massenmatrix = geschaetzte Kovarianz, und ihre Cholesky-Zerlegung
    mutable vector<double> v_;
    double eps_ = 0.1, mu_ = 0.0, h_ = 0.0, log_eps_mittel_ = 0.0;
    int64_t t_ = 0, gradienten_ = 0;
};

}  // namespace kr
