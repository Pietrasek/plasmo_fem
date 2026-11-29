"""
Dokładna analityczna teoria Mie dla jednorodnej sfery w ośrodku dielektrycznym.

Służy jako ZŁOTY BENCHMARK walidacyjny dla pełnofalowego solvera 3D FEM (NGSolve):
  1. Rozpraszanie fali płaskiej (Bohren & Huffman, 1983):
     - dokładne współczynniki multipolowe a_n, b_n (funkcje Riccatiego–Bessela/Hankela),
     - sprawności Q_ext, Q_sca, Q_abs oraz przekroje czynne sigma_ext, sigma_sca, sigma_abs,
     - możliwość wyodrębnienia wkładu czysto dipolowego (n=1) vs pełnego (n=1..N_max)
       do bezpośredniej oceny błędu przybliżenia dipolowego (CDA).
  2. Emisja spontaniczna dipola elektrycznego przy nanosferze (Chew, J. Chem. Phys. 87, 1355, 1987):
     - dokładny pełnofalowy czynnik Purcella F_P = Gamma_tot / Gamma_0,
     - rozkład na kanał promienisty Gamma_rad / Gamma_0 i straty omowe (quenching) Gamma_abs / Gamma_0,
     - osobno dla polaryzacji radialnej (L) oraz stycznej (T).

Konwencja czasowa: exp(-i * omega * t), fala wychodząca h_n^(1)(kr) ~ exp(+i*k*r)/(kr),
Im(eps_sphere) >= 0, Im(m) >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import spherical_jn, spherical_yn


@dataclass(frozen=True)
class MieCrossSections:
    """Wyniki dokładnej teorii Mie dla pojedynczej nanosfery."""

    wavelength_m: float
    radius_m: float
    eps_sphere: complex
    eps_bg: float
    size_param_x: float
    n_max: int
    Q_ext: float
    Q_sca: float
    Q_abs: float
    sigma_ext_m2: float
    sigma_sca_m2: float
    sigma_abs_m2: float
    Q_ext_dipole: float
    Q_sca_dipole: float
    Q_abs_dipole: float


@dataclass(frozen=True)
class MieDipolePurcell:
    """Dokładny pełnofalowy (Chew 1987) czynnik Purcella dipola przy pojedynczej sferze."""

    wavelength_m: float
    radius_m: float
    distance_h_m: float
    orientation: Literal["L", "T"]
    F_tot: float
    F_rad: float
    F_abs: float
    quantum_efficiency: float
    F_tot_dipole_only: float
    F_abs_higher_multipoles: float


def _wiscombe_n_max(x: float, extra_orders: int = 8) -> int:
    """Kryterium Wiscombe'a liczby rzędów multipolowych z zapasem bezpieczeństwa."""
    n_base = int(np.ceil(x + 4.0 * (x ** (1.0 / 3.0)) + 2.0))
    return max(n_base + extra_orders, 12)


def _riccati_bessel_psi(n: np.ndarray, z: complex) -> tuple[np.ndarray, np.ndarray]:
    """Funkcja Riccatiego–Bessela psi_n(z) = z * j_n(z) oraz jej pochodna psi_n'(z)."""
    jn = spherical_jn(n, z)
    jn_d = spherical_jn(n, z, derivative=True)
    psi = z * jn
    psi_d = jn + z * jn_d
    return psi, psi_d


def _riccati_hankel_xi(n: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Funkcja Riccatiego–Hankela 1. rodzaju xi_n(z) = z * (j_n(z) + i*y_n(z)) i xi_n'(z)."""
    jn = spherical_jn(n, z)
    jn_d = spherical_jn(n, z, derivative=True)
    yn = spherical_yn(n, z)
    yn_d = spherical_yn(n, z, derivative=True)
    hn1 = jn + 1j * yn
    hn1_d = jn_d + 1j * yn_d
    xi = z * hn1
    xi_d = hn1 + z * hn1_d
    return xi, xi_d


def mie_coefficients(
    x: float,
    m: complex,
    n_max: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Oblicza wektorowe współczynniki rozpraszania Mie (a_n, b_n) dla n = 1..n_max
    przy założeniu niemagnetycznych ośrodków (mu_s = mu_b = 1).

    Parametry
    ---------
    x : float
        Parametr rozmiaru x = k_bg * a = (2*pi*sqrt(eps_bg)/lambda) * a > 0.
    m : complex
        Względny współczynnik załamania m = sqrt(eps_sphere / eps_bg), Im(m) >= 0.
    n_max : int lub None
        Maksymalny rząd multipolowy (domyślnie kryterium Wiscombe'a).
    """
    if x <= 0.0:
        raise ValueError("Parametr rozmiaru x musi być dodatni.")
    m = complex(m)
    if m.imag < -1e-12:
        raise ValueError(
            f"Naruszenie konwencji czasowej exp(-i*omega*t): Im(m) = {m.imag:.3e} < 0."
        )
    if n_max is None:
        n_max = _wiscombe_n_max(x)

    n = np.arange(1, n_max + 1, dtype=int)
    mx = m * x

    psi_x, psid_x = _riccati_bessel_psi(n, x)
    psi_mx, psid_mx = _riccati_bessel_psi(n, mx)
    xi_x, xid_x = _riccati_hankel_xi(n, x)

    a_n = (m * psi_mx * psid_x - psi_x * psid_mx) / (m * psi_mx * xid_x - xi_x * psid_mx)
    b_n = (psi_mx * psid_x - m * psi_x * psid_mx) / (psi_mx * xid_x - m * xi_x * psid_mx)
    return a_n, b_n


def mie_efficiencies(
    wavelength_m: float,
    radius_m: float,
    eps_sphere: complex,
    eps_bg: float = 1.0,
    n_max: int | None = None,
) -> MieCrossSections:
    """
    Oblicza dokładne sprawności Q_ext, Q_sca, Q_abs i przekroje czynne sigma [m^2]
    jednorodnej nanosfery w bezstratnym ośrodku o przenikalności eps_bg > 0.
    """
    if eps_bg <= 0.0:
        raise ValueError("Ośrodek otaczający eps_bg musi być rzeczywisty i dodatni.")
    eps_s = complex(eps_sphere)
    if eps_s.imag < -1e-12:
        raise ValueError(
            f"Ośrodek pasywny musi mieć Im(eps_sphere) >= 0 w konwencji exp(-i*omega*t), "
            f"otrzymano {eps_s}."
        )

    n_bg = float(np.sqrt(eps_bg))
    k_bg = 2.0 * np.pi * n_bg / wavelength_m
    x = k_bg * radius_m

    # Pierwiastek zespolony w I ćwiartce (Re(m) >= 0, Im(m) >= 0)
    m = np.sqrt(eps_s / eps_bg)
    if m.imag < 0.0:
        m = -m

    if n_max is None:
        n_max = _wiscombe_n_max(x)

    a_n, b_n = mie_coefficients(x, m, n_max=n_max)
    n = np.arange(1, len(a_n) + 1, dtype=float)
    weights = 2.0 * n + 1.0
    pref = 2.0 / (x**2)

    q_ext = float(pref * np.sum(weights * np.real(a_n + b_n)))
    q_sca = float(pref * np.sum(weights * (np.abs(a_n) ** 2 + np.abs(b_n) ** 2)))
    q_abs = float(q_ext - q_sca)

    # Czysto dipolowy wkład (n=1, elektryczny + magnetyczny) dla analizy odstępstwa od CDA
    q_ext_dip = float(pref * 3.0 * np.real(a_n[0] + b_n[0]))
    q_sca_dip = float(pref * 3.0 * (abs(a_n[0]) ** 2 + abs(b_n[0]) ** 2))
    q_abs_dip = float(q_ext_dip - q_sca_dip)

    geom_area = float(np.pi * radius_m**2)
    return MieCrossSections(
        wavelength_m=float(wavelength_m),
        radius_m=float(radius_m),
        eps_sphere=eps_s,
        eps_bg=float(eps_bg),
        size_param_x=float(x),
        n_max=int(len(a_n)),
        Q_ext=q_ext,
        Q_sca=q_sca,
        Q_abs=q_abs,
        sigma_ext_m2=q_ext * geom_area,
        sigma_sca_m2=q_sca * geom_area,
        sigma_abs_m2=q_abs * geom_area,
        Q_ext_dipole=q_ext_dip,
        Q_sca_dipole=q_sca_dip,
        Q_abs_dipole=q_abs_dip,
    )


def mie_dipole_purcell(
    wavelength_m: float,
    radius_m: float,
    distance_h_m: float,
    eps_sphere: complex,
    eps_bg: float = 1.0,
    orientation: Literal["L", "T"] = "L",
    n_max: int | None = None,
) -> MieDipolePurcell:
    """
    Dokładne pełnofalowe (retardowane) szybkości emisji spontanicznej dipola
    elektrycznego umieszczonego w odległości `distance_h_m` od powierzchni nanosfery
    o promieniu `radius_m` (Chew 1987; Anger, Bharadwaj & Novotny 2006).

    Parametry
    ---------
    orientation : {'L', 'T'}
        'L' = dipol radialny (prostopadły do powierzchni sfery, wzdłuż osi łańcucha),
        'T' = dipol styczny (równoległy do powierzchni sfery, poprzeczny do osi łańcucha).
    """
    if distance_h_m <= 0.0:
        raise ValueError("Odległość dipola od powierzchni sfery h musi być dodatnia.")
    if orientation not in ("L", "T"):
        raise ValueError("Parametr orientation musi wynosić 'L' (radialny) lub 'T' (styczny).")

    n_bg = float(np.sqrt(eps_bg))
    k_bg = 2.0 * np.pi * n_bg / wavelength_m
    x = k_bg * radius_m
    r0 = radius_m + distance_h_m
    x0 = k_bg * r0

    m = np.sqrt(complex(eps_sphere) / eps_bg)
    if m.imag < 0.0:
        m = -m

    # Adaptacyjne sumowanie multipoli z zabezpieczeniem przed przepełnieniem float64
    # (dla małych h/a rzędy n ~ 65..80 mogą powodować |hn0|^2 > 1e308 przy a_n -> 0 => 0*inf = NaN).
    mx = m * x
    hard_n_max = int(n_max) if n_max is not None else 120
    n_min_check = max(10, _wiscombe_n_max(x, extra_orders=4))

    sum_tot = 0.0
    sum_rad = 0.0
    sum_abs_higher = 0.0
    tot_1 = 0.0
    small_streak = 0

    for n_ord in range(1, hard_n_max + 1):
        psi_x, psid_x = _riccati_bessel_psi(n_ord, x)
        psi_mx, psid_mx = _riccati_bessel_psi(n_ord, mx)
        xi_x, xid_x = _riccati_hankel_xi(n_ord, x)

        if (
            not (
                np.isfinite(psi_x)
                and np.isfinite(psid_x)
                and np.isfinite(psi_mx)
                and np.isfinite(psid_mx)
                and np.isfinite(xi_x)
                and np.isfinite(xid_x)
            )
            or abs(xi_x) > 1.0e140
            or abs(xid_x) > 1.0e140
        ):
            break

        denom_a = m * psi_mx * xid_x - xi_x * psid_mx
        denom_b = psi_mx * xid_x - m * xi_x * psid_mx
        if (
            not (np.isfinite(denom_a) and np.isfinite(denom_b))
            or abs(denom_a) == 0.0
            or abs(denom_b) == 0.0
        ):
            break

        a_n = complex((m * psi_mx * psid_x - psi_x * psid_mx) / denom_a)
        b_n = complex((psi_mx * psid_x - m * psi_x * psid_mx) / denom_b)

        jn0 = float(spherical_jn(n_ord, x0))
        yn0 = float(spherical_yn(n_ord, x0))
        hn0 = complex(jn0 + 1j * yn0)

        if (
            not (np.isfinite(a_n) and np.isfinite(b_n) and np.isfinite(hn0))
            or abs(hn0) > 1.0e140
            or abs(hn0 / x0) > 1.0e140
        ):
            break

        if orientation == "L":
            w = float(n_ord * (n_ord + 1) * (2 * n_ord + 1))
            hn0_x0 = hn0 / x0
            tot_t = -1.5 * w * float(np.real(a_n * (hn0_x0 * hn0_x0)))
            rad_t = 1.5 * w * (abs((jn0 - a_n * hn0) / x0) ** 2)
            rad0_t = 1.5 * w * (abs(jn0 / x0) ** 2)
        else:
            psi0, psi0_d = _riccati_bessel_psi(n_ord, x0)
            xi0, xi0_d = _riccati_hankel_xi(n_ord, x0)
            if (
                not (np.isfinite(psi0_d) and np.isfinite(xi0_d))
                or abs(xi0_d) > 1.0e140
                or abs(xi0_d / x0) > 1.0e140
            ):
                break
            w = float(2 * n_ord + 1)
            xi0_d_x0 = xi0_d / x0
            tot_t = -0.75 * w * float(np.real(b_n * (hn0 * hn0) + a_n * (xi0_d_x0 * xi0_d_x0)))
            rad_t = 0.75 * w * (abs(jn0 - b_n * hn0) ** 2 + abs((psi0_d - a_n * xi0_d) / x0) ** 2)
            rad0_t = 0.75 * w * (abs(jn0) ** 2 + abs(psi0_d / x0) ** 2)

        if not (np.isfinite(tot_t) and np.isfinite(rad_t) and np.isfinite(rad0_t)):
            break

        sum_tot += tot_t
        sum_rad += rad_t
        abs_t = tot_t - (rad_t - rad0_t)
        if n_ord == 1:
            tot_1 = tot_t
        else:
            sum_abs_higher += abs_t

        if n_max is None and n_ord >= n_min_check:
            scale_tot = max(abs(1.0 + sum_tot), 1.0)
            scale_rad = max(abs(sum_rad), 1.0)
            if abs(tot_t) < 1.0e-11 * scale_tot and abs(rad_t - rad0_t) < 1.0e-11 * scale_rad:
                small_streak += 1
                if small_streak >= 2:
                    break
            else:
                small_streak = 0

    F_tot = float(1.0 + sum_tot)
    F_rad = float(sum_rad)
    F_abs = float(max(F_tot - F_rad, 0.0))
    qe = float(F_rad / F_tot) if F_tot > 0.0 else 0.0
    F_tot_dip = float(1.0 + tot_1)
    F_abs_higher = float(max(sum_abs_higher, 0.0))

    return MieDipolePurcell(
        wavelength_m=float(wavelength_m),
        radius_m=float(radius_m),
        distance_h_m=float(distance_h_m),
        orientation=orientation,
        F_tot=F_tot,
        F_rad=F_rad,
        F_abs=F_abs,
        quantum_efficiency=qe,
        F_tot_dipole_only=F_tot_dip,
        F_abs_higher_multipoles=F_abs_higher,
    )


def mie_dipole_resonance_wavelength_m(
    radius_m: float,
    material: str = "Ag",
    eps_bg: float = 1.0,
    model: str = "rpa_drude",
    n_grid: int = 300,
) -> float:
    """
    Wyznacza dokładną pełnofalową długość fali rezonansu dipolowego (n=1, maksimum Q_ext_dipole)
    pojedynczej nanosfery z pełnym uwzględnieniem opóźnienia relatywistycznego i przesunięcia
    depolaryzacji dynamicznej O((k0*a)^2) (Kluczyk & Jacak, JQSRT 168, 78, 2016).
    """
    from .materials import epsilon_metal, frohlich_resonance_omega, omega_to_wavelength, wavelength_to_omega

    om_f = frohlich_resonance_omega(material, eps_env=eps_bg, model=model, radius_m=radius_m)
    wl_f = float(omega_to_wavelength(om_f))
    # Przesunięcie ku czerwieni z retardacji jest dodatnie: szukamy w [0.95*wl_f, 1.35*wl_f]
    wl_lo = max(195.0e-9, 0.94 * wl_f)
    wl_hi = min(1150.0e-9, 1.38 * wl_f)
    wls = np.linspace(wl_lo, wl_hi, n_grid)
    q_dip = np.empty_like(wls)
    for i, wl in enumerate(wls):
        eps_m = complex(epsilon_metal(wavelength_to_omega(wl), material=material, radius_m=radius_m, model=model))
        q_dip[i] = mie_efficiencies(float(wl), radius_m, eps_m, eps_bg, n_max=6).Q_ext_dipole
    return float(wls[int(np.argmax(q_dip))])

