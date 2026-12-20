"""Parameters for the Fraedrich energy balance model,
as used in Ashwin et al. (2012). Values from Table 1 unless stated."""

# --- Physical constants ---
SIGMA = 5.6704e-8            # Stefan-Boltzmann constant [W m^-2 K^-4]
SECONDS_PER_YEAR = 3.15576e7 # Julian year [s]

# --- Baseline model parameters (Ashwin et al. 2012, Table 1) ---
I0 = 1366.0                  # solar constant [W m^-2]
M = 1.0                      # solar factor [-]
E_SA = 0.62                  # effective emissivity [-]
A2 = 1.6927                  # albedo intercept [-]
B2 = 1.690e-5                # albedo curvature [K^-2]
C = 1.0e8                    # heat capacity [J m^-2 K^-1] (Ashwin et al. 2012, Table 1)

# --- Heat capacity check: C = RHO_W * C_W * H_MIX * F_OCEAN ---
RHO_W = 1025.0               # seawater density [kg m^-3]
C_W = 3990.0                 # seawater specific heat [J kg^-1 K^-1]
H_MIX = 30.0                 # mixed-layer depth [m]
F_OCEAN = 0.708              # ocean fraction [-]

# --- B-tipping (Ashwin Fig. 7d) ---
A2_B = 1.2
B2_B = 1.04e-5               # [K^-2]
M_RATE_B = -0.0004           # change in m per year [yr^-1]

# --- N-tipping (Ashwin Fig. 7c) ---
NOISE_N = 1.0                # noise intensity [1/yr], Ashwin et al. 2012, Eq. 4.4

# --- R-tipping (Ashwin Fig. 7a,b) ---
B2_INIT = 1.690e-5           # [K^-2]
B2_FINAL = 1.8350e-5         # [K^-2]
A2_INIT = 1.6927
A2_FINAL = 1.8168
T0_R = 290.0                 # initial temperature [K]
L0_R = 1e-6                  # initial value of l [-]
R_VALUES = [0.17, 0.19]      # rates [yr^-1]