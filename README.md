# `plasmo_fem`

**Otwarte oprogramowanie naukowe 3D FEM (NGSolve / Netgen) do pełnofalowej weryfikacji falowodów plazmono-polarytonowych na bazie metalicznych nanołańcuchów oraz ich sprzężenia z emiterami kwantowymi.**

Pakiet stanowi modularny, w 100% odtwarzalny zamiennik komercyjnego pakietu COMSOL Multiphysics (Moduł K2 oraz pełnofalowa weryfikacja Modułów K1, K3 i K6 pracy inżynierskiej *„Plazmono-polarytony w metalicznych nanołańcuchach jako poddyfrakcyjne magistrale kwantowe dla skalowalnych układów qubitowych”*), umożliwiając weryfikację 1:1 obliczeń analityczno-numerycznych modelu sprzężonych dipoli (CDA).

---

## Kluczowe własności fizyczne i numeryczne

- **Konwencja czasowa**: konsekwentnie w całym pakiecie $\mathbf{E}(\mathbf{r}, t) = \mathrm{Re}[\mathbf{E}(\mathbf{r})\,e^{-i\omega t}]$, co implikuje $\mathrm{Im}(\varepsilon_r) > 0$ dla ośrodków stratnych, falę wychodzącą $e^{+ikr}$ oraz zespolony parametr PML $\mathrm{Im}(\alpha) > 0$.
- **Wektorowe elementy skończone Nédéleca (`HCurl`)**: brak modów pasożytniczych (*spurious modes*), konfigurowalny rząd wielomianów (`order=2` lub `3`), statyczna kondensacja wewnętrznych stopni swobody (`eliminate_internal=True`) i kompleksowa symetryczna faktoryzacja $LDL^T$ (`sparsecholesky`).
- **Dwa tryby modeli materiałowych (`materials.py`)**:
  - `rpa_drude` (domyślny, weryfikacja 1:1 z CDA): $\gamma(a) = v_F/\lambda_B + C v_F/a$, $\varepsilon_m(\omega, a) = 1 - \omega_p^2 / (\omega^2 + i\gamma(a)\omega)$ ze stałymi identycznymi z notatnikiem CDA dla Au, Ag i Cu.
  - `johnson_christy` (opcjonalny, zakres widzialny/NIR): interpolacja PCHIP danych tablicowych Johnsona i Christy'ego (1972) z opcjonalną poprawką powierzchniową Kreibiga–Vollmera $\Delta\gamma_{\text{surf}}(a)$.
  - `epsilon_silicon`: interpolacja PCHIP danych optycznych krystalicznego krzemu c-Si (Aspnes & Studna 1983 / Green 2008) dla Modułu K6.
- **Sformułowanie pola rozproszonego (*scattered-field*)**:
  - Fala płaska: $\nabla\times(\nabla\times \mathbf{E}_{\text{sc}}) - k_0^2 \varepsilon_r \mathbf{E}_{\text{sc}} = k_0^2(\varepsilon_r - \varepsilon_{\text{bg}})\mathbf{E}_{\text{inc}}$.
  - Lokalny emiter dipolowy: rozkład $\mathbf{E}_{\text{tot}} = \mathbf{E}_{\text{dip}} + \mathbf{E}_{\text{sc}}$ z dokładnym analitycznym polem dipola (brak osobliwości $1/r^3$ na siatce, wielokrotne wykorzystanie faktoryzacji macierzy przy skanie odległości $h$) oraz zregularyzowane źródło prądowe Gaussa (z jawnym wykluczeniem domeny podłoża c-Si) dla geometrii niejednorodnych (K6).
- **Redukcja pamięci RAM przez symetrię 1/4 geometrii (PEC/PMC)**: automatyczny dobór warunków brzegowych dla polaryzacji L i T (~4-krotna redukcja stopni swobody zweryfikowana testem `tests/test_symmetry.py`).

---

## Instalacja

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

## Szybki start i uruchomienie testów

```bash
# Pełny zestaw 16 testów jednostkowych i integracyjnych (materiały, Mie + PML + Chew, symetria 1/4 vs 3D, K6)
pytest -v

# Szybka walidacja CLI (pojedyncza sfera Ag vs dokładna teoria Mie)
plasmo-fem-validate --material Ag --radius-nm 15 --wavelength-nm 252

# Pełna seria skryptów obliczeniowych dla pracy inżynierskiej
python scripts/run_01_validation.py     # Benchmark Mie (kwadrupol + dipol), zbieżność siatki (a/3..a/7), test PML, Drude vs J-C
python scripts/run_02_chain_K2.py       # Moduł K2: mapy 2D (Rys. R5), fala płaska + widmo, FWHM vs lambda/2, pol. L vs T, d/a=2.2
python scripts/run_03_emitter_K3.py     # Moduł K3: F_tot(h), F_rad/F_abs, quenching, beta_guided(h), J_AB/Gamma_AB, kontrast L vs T
python scripts/run_04_substrate_K6.py   # Moduł K6: zbieżność siatki w c-Si (N=5) + skan warstwy dystansowej SiO2 (0..40 nm)
```

---

## Struktura repozytorium

```text
plasmo_fem/
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── src/plasmo_fem/
│   ├── __init__.py
│   ├── cli.py                # Narzędzie CLI `plasmo-fem-validate`
│   ├── materials.py          # Modele RPA-Drude (1:1 z CDA), Johnson-Christy i c-Si
│   ├── mie_analytic.py       # Dokładna teoria Mie (Bohren-Huffman) i Chew (1987) z adaptacyjną ochroną float64
│   ├── geometry.py           # Parametryczna geometria 3D OCC/Netgen: sfera, łańcuch, air_gap, PML, 1/4 sym., podłoże c-Si
│   ├── solver.py             # Rdzeń NGSolve HCurl (scattered-field, dipol, źródło Gaussa bez podłoża, kondensacja statyczna)
│   ├── postprocess.py        # Q_ext/Q_abs/Q_sca, Poynting, mapy |E|, FWHM vs lambda/2, analyze_chain_decay, F_P, beta, J_AB/Gamma_AB
│   ├── compare_cda.py        # Wczytywanie CSV z modelu CDA i wierna 1:1 implementacja skończonego łańcucha CDA
│   └── plotting.py           # Wykresy publikacyjne 300 DPI (język polski, styl pracy)
├── tests/
│   ├── test_materials.py             # Stałe 1:1 z CDA, Im(eps) > 0, granica Rayleigha, spójność CSV CDA
│   ├── test_mie_benchmark.py         # Złoty benchmark 3D FEM vs Mie/Chew, PML, J-C (520 nm), regresja float64 dla h=1..2.5 nm
│   ├── test_postprocess_and_k6.py    # Detekcja fali stojącej (analyze_chain_decay) i wykluczenie c-Si ze źródła w K6
│   └── test_symmetry.py              # Redukcja symetrii 1/4 PEC/PMC vs pełne 3D (N=1 i N=3, pol. L i T)
├── scripts/
│   ├── run_01_validation.py
│   ├── run_02_chain_K2.py
│   ├── run_03_emitter_K3.py
│   └── run_04_substrate_K6.py
└── outputs/
    ├── dane_csv_fem/                 # 14 zweryfikowanych plików CSV:
    │   ├── val_01_mie_spectrum.csv
    │   ├── val_01_mesh_convergence.csv
    │   ├── val_01_pml_convergence.csv
    │   ├── val_01_pml_profile.csv
    │   ├── val_01_drude_vs_jc.csv
    │   ├── k2_summary_fem_vs_cda.csv
    │   ├── k2_sphere_decay_profiles.csv
    │   ├── k2_transverse_profiles_fwhm.csv
    │   ├── k2_chain_spectrum_Ag_a15_da3_N10.csv
    │   ├── k2_gap_convergence_da22.csv
    │   ├── k3_emitter_fem_vs_cda.csv
    │   ├── k3_pol_L_vs_T_fem_vs_cda.csv
    │   ├── val_04_k6_si_mesh_convergence.csv
    │   └── k6_substrate_fem_vs_cda.csv
    └── wykresy_fem/                  # 10 publikacyjnych wykresów PNG (300 DPI):
        ├── walidacja_Mie_siatka_PML.png
        ├── porownanie_RPA_Drude_vs_Johnson_Christy.png
        ├── R5_mapa_pola_Ag_a15_da3_N10_L.png
        ├── R5_mapa_pola_Au_a15_da3_N10_L.png
        ├── R5_mapa_pola_Ag_a15_da22_N7_L.png
        ├── K2_fala_plaska_mapa_i_widmo_Ag_a15_da3_N10.png
        ├── K2_porownanie_FEM_vs_CDA.png
        ├── K3_weryfikacja_FEM_Ag.png
        ├── K3_weryfikacja_FEM_Au.png
        └── K6_weryfikacja_FEM_podloze_Si.png
```

---

## Zweryfikowane wyniki benchmarków (NGSolve 6.2, `HCurl`, `order=2`)

### 1. Walidacja Mie, zbieżność siatki i domeny PML (`val_01_*.csv`)

Test zbieżności siatki przeprowadzono dokładnie w głównym maksimum rezonansu dipolowego srebra ($\lambda = 252{,}0\text{ nm}$, $a = 15\text{ nm}$, model RPA–Drude, $Q_{\text{ext}}^{\text{Mie}} = 30{,}289$, symetria 1/4 PEC/PMC; plik `val_01_mesh_convergence.csv`):

| Siatka w metalu | Czworościany | DOF (`HCurl`) | Czas [s] | Błąd $Q_{\text{ext}}$ | Błąd $Q_{\text{sca}}$ | Błąd $Q_{\text{abs}}$ | Bilans Poyntinga |
|---|---:|---:|---:|---:|---:|---:|---:|
| $h = a/3$ | 3 560 | 38 313 | 2,81 | $-0{,}065\%$ | $-0{,}143\%$ | $+0{,}121\%$ | $0{,}404\%$ |
| $h = a/5$ | 8 602 | 89 469 | 20,45 | $+0{,}002\%$ | $+0{,}004\%$ | $-0{,}001\%$ | $0{,}177\%$ |
| $h = a/7$ | 15 135 | 154 425 | 73,03 | $+0{,}003\%$ | $+0{,}005\%$ | $-0{,}002\%$ | $0{,}092\%$ |

- **Pik kwadrupolowy ($\lambda = 221{,}0\text{ nm}$):** $Q_{\text{ext}}^{\text{Mie}} = 2{,}888$ vs $Q_{\text{ext}}^{\text{FEM}} = 2{,}892$ (**$+0{,}12\%$**, błąd $Q_{\text{abs}}$: $+0{,}13\%$).
- **Test wrażliwości na rozmiar i grubość domeny PML (`val_01_pml_convergence.csv`, $\lambda = 252{,}0\text{ nm}$):**
  - $R_{\text{in}} = 75\text{ nm},\ R_{\text{out}} = 145\text{ nm}$ ($t_{\text{PML}} = 70\text{ nm}$, 36 936 DOF): $\delta Q_{\text{ext}} = -0{,}66\%$, bilans Poyntinga $0{,}60\%$.
  - $R_{\text{in}} = 102\text{ nm},\ R_{\text{out}} = 210\text{ nm}$ ($t_{\text{PML}} = 108\text{ nm}$, 70 239 DOF): $\delta Q_{\text{ext}} = +0{,}17\%$, bilans Poyntinga $0{,}31\%$.
  - $R_{\text{in}} = 135\text{ nm},\ R_{\text{out}} = 260\text{ nm}$ ($t_{\text{PML}} = 125\text{ nm}$, 128 691 DOF): $\delta Q_{\text{ext}} = -0{,}27\%$, bilans Poyntinga $0{,}67\%$.
- **Profil radialny PML (`val_01_pml_profile.csv`):** dodatnie nachylenie fazy $d\phi/dr = +0{,}0153\text{ nm}^{-1} > 0$ (fala wychodząca $e^{+ikr}$) oraz ściśle monotoniczny zanik amplitudy w PML (`ratio = 0.0053`, tłumienie ~190×).
- **Przejście RPA–Drude (UV) → Johnson–Christy (VIS) (`val_01_drude_vs_jc.csv`):** błędy FEM vs Mie poniżej $0{,}35\%$ na wszystkich maksimach — Ag RPA ($252\text{ nm}$: $+0{,}15\%$), Ag J–C ($355\text{ nm}$: $+0{,}15\%$), Au RPA ($263\text{ nm}$: $+0{,}31\%$), Au J–C ($520\text{ nm}$: $+0{,}34\%$).

![Walidacja 3D FEM względem dokładnej teorii Mie, zbieżność siatki i weryfikacja PML](outputs/wykresy_fem/walidacja_Mie_siatka_PML.png)

---

### 2. Weryfikacja symetrii 1/4 geometrii (PEC/PMC vs pełne 3D, `tests/test_symmetry.py`)

- Redukcja liczby czworościanów dla łańcucha $N = 3$ (Au): **~4×**, redukcja DOF: **> 3,2×**.
- Zgodność całkowitego czynnika Purcella $F_{\text{tot}}$ z pełnym modelem 3D bez symetrii: **$< 1{,}5\%$** zarówno dla polaryzacji podłużnej L (PMC/PMC), jak i poprzecznej T (PEC/PMC).

---

### 3. Moduł K2: rozkład pola, konfinacja poddyfrakcyjna FWHM i kontrast L vs T (`k2_*.csv`)

Zestawienie 5 wariantów referencyjnych z pliku `k2_summary_fem_vs_cda.csv` (emiter w $h = 12\text{ nm}$ oraz pobudzenie falą płaską):

| Konfiguracja | $\lambda_{\text{FEM}}$ ($\Delta\lambda_{\text{ret}}$) | $\beta_{\text{guided}}$ (FEM / CDA) | Hot-spot (PW) | $\text{FWHM}_{|\mathbf{E}|^2}$ szczelina (vs $\lambda/2$) | $T_{\text{end}}$ (FEM) | $L_{\text{OLS}}$ [$\mu$m] ($R^2$, reżim FEM) |
|---|---:|---:|---:|---:|---:|---|
| Ag (L), $a=15\text{ nm}$, $d/a=3{,}0$, $N=10$ | $254{,}7\text{ nm}$ ($+13{,}9$) | **0,638** / 0,471 | 31,5× | **14,3 nm** (**8,9×**) | 0,600 | 0,276 ($R^2=0{,}40$, `standing_wave`) |
| Ag (T), $a=15\text{ nm}$, $d/a=3{,}0$, $N=10$ | $258{,}6\text{ nm}$ ($+14{,}1$) | **0,190** / 0,217 | 21,9× | 55,5 nm (2,3×) | 0,003 | 0,088 ($R^2=0{,}65$, `standing_wave`) |
| Au (L), $a=15\text{ nm}$, $d/a=3{,}0$, $N=10$ | $266{,}2\text{ nm}$ ($+13{,}1$) | **0,662** / 0,535 | 31,7× | **14,2 nm** (**9,4×**) | 0,512 | 0,254 ($R^2=0{,}46$, `standing_wave`) |
| Ag (L), $a=20\text{ nm}$, $d/a=3{,}0$, $N=10$ | $264{,}2\text{ nm}$ ($+23{,}5$) | **0,414** / 0,197 | 18,7× | 20,3 nm (6,5×) | 0,618 | 0,446 ($R^2=0{,}23$, `standing_wave`) |
| Ag (L), $a=15\text{ nm}$, $d/a=2{,}2$, $N=7$ | $254{,}7\text{ nm}$ ($+13{,}9$) | 0,122 / 0,592 | **63,9×** | **5,0 nm** (**25,4×**) | 0,0001 | 0,017 ($R^2=0{,}91$, `stop_band`; CDA: `non_decaying`) |

- **Kontrast polaryzacji L vs T (`Ag_a15_da3_N10`):** polaryzacja podłużna L daje 5,2× wyższy czynnik Purcella ($F_{\text{tot}} = 36{,}68$ vs $7{,}07$), 3,4× wyższą sprawność sprzężenia $\beta_{\text{guided}}$, 200× wyższą transmisję końcową $T_{\text{end}}$ i 3,9× silniejsze zawężenie poprzeczne modu.
- **Zbieżność hot-spotu w ciasnej szczelinie $d/a = 2{,}2$ (`k2_gap_convergence_da22.csv`):** siatka bazowa bez strefy `air_gap` (`105 099` DOF) daje `62,36×` ($Q_{\text{ext}} = 0{,}6211$), a siatka z lokalnym zagęszczeniem `h_gap = 1,45 nm`, `h_metal = 2,9 nm` (`171 549` DOF) daje **`63,89×`** ($Q_{\text{ext}} = 0{,}6155$, różnica `2,40%`). Załamanie propagacji (`stop_band`, $T_{\text{end}} = 10^{-4}$) potwierdza granicę stosowalności przybliżenia dipolowego $d/a \ge 3{,}0$.
- **Widmo kolektywne łańcucha w fali płaskiej (`k2_chain_spectrum_Ag_a15_da3_N10.csv`):** wyraźny przesunięty ku czerwieni kolektywny rezonans podłużny przy $\lambda = 280{,}0\text{ nm}$ ($Q_{\text{ext}} = 10{,}81$, $Q_{\text{abs}} = 1{,}32$, hot-spot `29,2×`).

![Rozkład pola 3D FEM i propagacja plazmono-polarytonu w nanołańcuchu Ag (N=10, d/a=3.0, pol. L)](outputs/wykresy_fem/R5_mapa_pola_Ag_a15_da3_N10_L.png)

---

### 4. Moduł K3: sprzężenie emitera kwantowego $F_P(h)$, quenching i $\beta_{\text{guided}}(h)$ (`k3_*.csv`)

Skan odległości emitera $h \in [2{,}5,\ 35]\text{ nm}$ dla $a = 15\text{ nm}$, $d/a = 3{,}0$, $N = 7$ (`k3_emitter_fem_vs_cda.csv`, `k3_pol_L_vs_T_fem_vs_cda.csv`):

- **Okno optymalne $h \in [8,\ 20]\text{ nm}$:** przy $h = 2{,}5\text{ nm}$ silny wielomultipolowy quenching obniża $\beta_{\text{guided}}$ do `0,403` (Ag) i `0,419` (Au); maksimum sprzężenia osiągane jest przy $h = 15\text{ nm}$ ($\beta_{\text{guided}} = 0{,}536$ dla Ag i `0,580` dla Au).
- **Wartości referencyjne przy $h = 12\text{ nm}$ (pol. L):**
  - **Ag:** $F_{\text{tot}} = 42{,}63$ (CDA `21,62`), $\beta_{\text{guided}} = 0{,}534$ (CDA `0,466`), $|J_{AB}|/\gamma_0 = 15{,}03$ (CDA `14,09`), $|\Gamma_{AB}|/\gamma_0 = 31{,}64 \le F_{\text{tot}}$.
  - **Au:** $F_{\text{tot}} = 47{,}24$ (CDA `23,61`), $\beta_{\text{guided}} = 0{,}576$ (CDA `0,531`), $|J_{AB}|/\gamma_0 = 16{,}63$ (CDA `16,14`), $|\Gamma_{AB}|/\gamma_0 = 33{,}68 \le F_{\text{tot}}$.
- **Kontrast polaryzacji L vs T ($h = 12\text{ nm}$):** dla polaryzacji poprzecznej T uzyskano $F_{\text{tot}} = 7{,}07$ (CDA `6,61`), $\beta_{\text{guided}} = 0{,}188$ (CDA `0,210`) dla Ag oraz $F_{\text{tot}} = 8{,}97$ (CDA `7,96`), $\beta_{\text{guided}} = 0{,}204$ (CDA `0,217`) dla Au (~3× mniejsza sprawność przekazu niż dla polaryzacji L).

![Pełnofalowa weryfikacja 3D FEM sprzężenia emitera kwantowego z nanołańcuchem Ag](outputs/wykresy_fem/K3_weryfikacja_FEM_Ag.png)

---

### 5. Moduł K6: podłoże c-Si i warstwa dystansowa $\mathrm{SiO}_2$ (`val_04_*.csv`, `k6_*.csv`)

Układ: Ag, $a = 15\text{ nm}$, $d = 3a$, $N = 5$ w dielektryku $\mathrm{SiO}_2$ ($\varepsilon_d = 2{,}10$) nad absorbującym krystalicznym krzemem c-Si przy $\lambda = 342{,}72\text{ nm}$ ($0{,}990\,\omega_{\text{Mie}}$, głębokość wnikania mocy w c-Si $\delta_I = 9{,}0\text{ nm}$, $\lambda_{\text{Si}} = 64{,}8\text{ nm}$).

- **3-poziomowy test zbieżności siatki w c-Si przy $h_{\text{spacer}} = 0\text{ nm}$ (`val_04_k6_si_mesh_convergence.csv`):**

| Poziom siatki | `h_sub_near / h_sub / h_pml_sub` [nm] | DOF | $P_{\text{Si}} / P_{\text{metal}}$ | Zmiana wzgl. poprzedniej | $P_{\text{metal}} / (P_{\text{metal}} + P_{\text{Si}})$ |
|---|---:|---:|---:|---:|---:|
| `coarse_si` | 10,0 / 28,0 / 40,0 | 90 381 | 1,8953 | — | 34,54% |
| `medium_si` | 5,8 / 18,0 / 22,0 | 127 032 | 1,8937 | $-0{,}08\%$ | 34,56% |
| `converged_si` | **5,0 / 16,0 / 20,0** | **165 933** | **1,9287** | **$+1{,}85\%$ ($< 5\%$)** | **34,15%** |

- **Skan grubości warstwy dystansowej $\mathrm{SiO}_2$ (`k6_substrate_fem_vs_cda.csv`, bez obcinania $T(h)/T_{\text{SiO}_2}$):**
  - **$h_{\text{spacer}} = 0\text{ nm}$ ($h_{\text{eff}} = 0{,}5\text{ nm}$):** udział mocy w metalu $P_{\text{metal}}/(P_{\text{metal}}+P_{\text{Si}}) = 34{,}2\%$ (bez $P_{\text{rad}}$), $P_{\text{Si}}/P_{\text{metal}} = 1{,}93$, transmisja łańcucha $T/T_{\text{SiO}_2} = 8{,}6\%$.
  - **$h_{\text{spacer}} = 15\text{ nm}$:** udział mocy w metalu `74,4%` (odzysk $L_{\text{prop}}$ w modelu FGR CDA: `71,2%`), stosunek strat $P_{\text{Si}}/P_{\text{metal}} = 0{,}34$ (CDA FGR: `0,37`), transmisja łańcucha $T/T_{\text{SiO}_2} = 91{,}1\%$.
  - **$h_{\text{spacer}} = 25\text{–}40\text{ nm}$:** udział mocy w metalu osiąga `80,6–85,2%` (resztkowa ~15% absorpcja promienistego pola dalekiego w c-Si), natomiast transmisja końca łańcucha osiąga pełny odzysk `101,8–103,9%` (konstruktywna interferencja od granicy $\mathrm{SiO}_2/\mathrm{Si}$), co w pełni potwierdza rekomendację projektową $h_{\text{spacer}} \ge 20\text{ nm}$.

![Pełnofalowa weryfikacja 3D FEM wpływu podłoża c-Si i warstwy dystansowej SiO2](outputs/wykresy_fem/K6_weryfikacja_FEM_podloze_Si.png)

---

## Powtarzalność i testy automatyczne

- **Zestaw testów `pytest -v`:** **16/16 PASSED** (`0` ostrzeżeń, w tym testy stałych 1:1 z CDA, walidacja 3D FEM vs Mie/Chew/PML, test odporności `float64` dla $h = 1{,}0\text{–}2{,}5\text{ nm}$, symetria 1/4 vs pełne 3D oraz weryfikacja wykluczenia podłoża ze źródła w K6).
- **Niezależny audyt powtarzalności wszystkich 14 plików CSV:**
  - **100% determinizm siatkowania Netgen/OpenCASCADE** (identyczna liczba czworościanów `n_tets` i stopni swobody `ndof` między niezależnymi przebiegami).
  - **6 z 14 plików CSV fizycznie identycznych bitowo** (w tym 4 ściśle bitowo: `k2_summary_fem_vs_cda.csv`, `k2_gap_convergence_da22.csv`, `k3_emitter_fem_vs_cda.csv`, `k3_pol_L_vs_T_fem_vs_cda.csv`), a pozostałe 8 plików zapisanych w pełnej precyzji `float64` wykazuje wyłącznie naturalny szum wielowątkowej faktoryzacji $LDL^T$ ($\Delta_{\max,\text{rel}} \le 1{,}13 \times 10^{-11}$ dla surowych wielkości fizycznych).
  - **Niezmienniki fizyczne:** `0` wartości `Inf`, 100% dodatniości strat ($P_{\text{abs}}, P_{\text{Si}} > 0$) oraz 100% spełnienia nierówności QED $|\Gamma_{AB}| \le F_{\text{tot}}$ we wszystkich punktach K2 i K3.

---

## Licencja

Projekt udostępniany na licencji MIT (zob. plik `LICENSE`).
