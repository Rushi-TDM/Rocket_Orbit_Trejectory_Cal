import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import simulation as sim
plt.rcParams.update({
    'font.size': 10,          # General text size
    'axes.labelsize': 10,     # X and Y label size
    'axes.titlesize': 12,     # Chart title size
    'xtick.labelsize': 9,     # X-axis tick numbers
    'ytick.labelsize': 9,     # Y-axis tick numbers
    'legend.fontsize': 9,     # Legend size
    'figure.titlesize': 14    # Large figure title size (if used)
})
st.set_page_config(layout="wide", page_title="2D Rocket Trajectory Simulator")
st.title("2D Rocket Trajectory Simulator")
st.markdown("Optimize launch parameter, execute a gravity turn, and attempt to reach orbit")

presets = {
    "Falcon 9 (stage1 - Suborbital/Landing":{
        "m_dry": 25600.0,
        "m_prop": 395700.0,
        "m_payload": 5000.0,
        "f_sl": 7607000.0,
        "f_vac": 8227000.0,
        "isp": 311.0,
        "burn_time": 162.0,
        "area": 10.7,
        "cd": 0.5,
        "pitch_alt": 1500.0,
        "pitch_angle": 1.5
    },
    "Small Sat Launcher (Light Orbital)": {
        "m_dry": 1500.0,
        "m_prop": 25000.0,
        "m_payload": 300.0,
        "f_sl": 300000.0,
        "f_vac": 340000.0,
        "isp": 300.0,
        "burn_time": 150.0,
        "area": 1.1,
        "cd": 0.4,
        "pitch_alt": 1000.0,
        "pitch_angle": 2.0
    }
}

st.sidebar.header("Rocket Configuration")
preset_name = st.sidebar.selectbox("Load Preset Parameters", list(presets.keys())+["Custom"])

if preset_name != "Custom":
    defaults = presets[preset_name]
else:
    defaults = {
        "m_dry": 20000.0, "m_prop": 200000.0, "m_payload": 2000.0,
        "f_sl": 3500000.0, "f_vac": 4000000.0, "isp": 300.0, "burn_time": 180.0,
        "area": 8.0, "cd": 0.5, "pitch_alt": 1000.0, "pitch_angle": 2.0
    }

my_dry = st.sidebar.number_input("Dry Mass (kg)",value=float(defaults["m_dry"]),step=100.0)
m_prop = st.sidebar.number_input("Propellant Mass (kg)",value=float(defaults["m_prop"]),step=1000.0)
m_payload = st.sidebar.number_input("Payload Mass (kg)",value=float(defaults["m_payload"]),step=50.0)
f_sl = st.sidebar.number_input("Sea-Level Thrust (N)",value=float(defaults["f_sl"]),step=10000.0)
f_vac = st.sidebar.number_input("Vacuum Thrust (N)",value=float(defaults["f_vac"]),step=10000.0)
isp = st.sidebar.number_input("Specific Impulse (s)",150.0,460.0,value=float(defaults["isp"]))
burn_time = st.sidebar.number_input("Engine Burn Time (s)",value=float(defaults["burn_time"]),step=1.0)
area = st.sidebar.number_input("Cross_sectional Area (m²)",value=float(defaults["area"]),step=1.0)
cd = st.sidebar.slider("Drag Coefficient (Cd)",0.05,1.2,float(defaults["cd"]))

st.sidebar.header("Guidance / Steering")
pitch_alt = st.sidebar.slider("Pitch Kick Altitude (m)", 500.0, 5000.0,float(defaults["pitch_alt"]),step=100.0)
pitch_angle = st.sidebar.slider("Pitch Kick Angle (deg)", 0.1, 10.0, float(defaults["pitch_angle"]),step=0.1)

params = {
    "m_dry": my_dry, 'm_prop': m_prop, 'm_payload': m_payload,
    'f_sl': f_sl, 'f_vac': f_vac, 'isp': isp, 'burn_time': burn_time,
    'area': area, 'cd': cd, 'a_nozzle': 1.0,  # default nozzle area
    'pitch_alt': pitch_alt, 'pitch_angle': pitch_angle
}

history = sim.run_simulation(params,dt=1.0,max_time=1200)
df = pd.DataFrame(history)

max_alt_km = df["altitude"].max() /1000.0
max_speed_ms = df["speed"].max()
max_g = df["g_force"].max()
max_q_pa = df["dynamic_pressure"].max()

has_reached_orbit = (max_alt_km >150.0) and (max_speed_ms>7400.0)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Apogee (Max Altitude)",f"{max_alt_km:.2f} km")
kpi2.metric("Max Velocity",f"{max_speed_ms:.2f} m/s",f"{max_speed_ms/343.0:.1f} Mach")
kpi3.metric("Max G-Force",f"{max_g:.2f} Gs")
kpi4.metric("Max-Q (Dynamic Pressure)",f"{max_q_pa/1000.0:.2f} kPa")

if has_reached_orbit:
    st.success("MISSION SUCCESS: ORBIT REACHED")
else:
    st.warning("SUBORBITAL / CRASH: The rocket did not achieve a stable orbit. Adjust parameters to improve velocity and guidance.")

tab1, tab2, = st.tabs(["2D Trajectory Plot","Telemetry Chart"])

with tab1:

    fig, ax = plt.subplots(figsize=(10, 6))

    theta_earth = np.linspace(0, 2*np.pi, 200)
    ax.plot(sim.R_E * np.cos(theta_earth), sim.R_E * np.sin(theta_earth), 'g--', label="Earth's Surface")
    ax.fill(sim.R_E * np.cos(theta_earth), sim.R_E * np.sin(theta_earth), facecolor="lightgreen", alpha=0.3)

    # Plot Rocket trajectory
    ax.plot(df['x'], df['y'], 'r-', label="Rocket Path", linewidth=2.5)
    y_min = sim.R_E - 50000
    y_max = df['y'].max() + 100000
    y_span = y_max - y_min

    # Center the X axis on the rocket's average downrange position
    x_center = (df['x'].max() + df['x'].min()) / 2

    ax.set_ylim([y_min, y_max])
    ax.set_xlim([x_center - y_span / 2, x_center + y_span / 2])  # Matches horizontal span to vertical span
    # Set plot bounds around the launch site
    ax.set_aspect('equal')


    ax.set_xlabel("Downrange Distance (m)", fontsize=10)
    ax.set_ylabel("Altitude / Height (m)", fontsize = 10)
    ax.set_title("2D Trajectory over Earth Curvature",fontsize = 12,fontweight='bold')
    ax.grid(True, linestyle=':')
    ax.tick_params(axis='both', which='major', labelsize=9)
    ax.legend(fontsize=9)
    st.pyplot(fig, use_container_width=True)
with tab2:
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))

    # 1. Altitude vs Time
    axs[0, 0].plot(df['time'], df['altitude'] / 1000.0, color='blue')
    axs[0, 0].set_title("Altitude vs Time")
    axs[0, 0].set_ylabel("Altitude (km)")
    axs[0, 0].grid(True)

    # 2. Speed vs Time
    axs[0, 1].plot(df['time'], df['speed'], color='red')
    axs[0, 1].set_title("Speed vs Time")
    axs[0, 1].set_ylabel("Speed (m/s)")
    axs[0, 1].grid(True)

    # 3. G-Force vs Time
    axs[1, 0].plot(df['time'], df['g_force'], color='orange')
    axs[1, 0].set_title("G-Force vs Time")
    axs[1, 0].set_ylabel("Gs")
    axs[1, 0].grid(True)

    # 4. Remaining Propellant vs Time
    axs[1, 1].plot(df['time'], df['m_prop'], color='green')
    axs[1, 1].set_title("Propellant Mass vs Time")
    axs[1, 1].set_ylabel("Mass (kg)")
    axs[1, 1].grid(True)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
