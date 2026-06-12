import numpy as np

R_E = 6371000.0
MU = 3.986004418e14
P_SL = 101325.0
RHO_SL = 1.225
H_SCALE = 8500.0
G_0 = 9.80665

def get_atmosphere(altitude):
    if altitude < 0:
        return RHO_SL,P_SL
    elif altitude > 100000:
        return 0,0
    density = RHO_SL * np.exp(-altitude/H_SCALE)
    pressure = P_SL * np.exp(-altitude/H_SCALE)
    return density, pressure

def get_gravity(x,y):

    r = np.sqrt(x**2 + y**2)
    if r == 0:
        return 0.0,0.0
    g_mag = -MU/(r**2)
    gx = g_mag*(x/r)
    gy = g_mag*(y/r)
    return gx,gy

def rocket_derivatives(t, Y, params):
    x,y,vx,vy,m_prop = Y

    m_dry = params['m_dry']
    m_payload = params['m_payload']
    f_sl = params['f_sl']
    f_vac = params['f_vac']
    isp = params['isp']
    area = params['area']
    cd = params['cd']
    a_nozzle = params['a_nozzle']
    pitch_alt = params['pitch_alt']
    pitch_angle_deg = params['pitch_angle']

    r = np.sqrt(x**2 + y**2)
    altitude = r - R_E

    if altitude <0:
        return [0.0,0.0,0.0,0.0,0.0]

    total_mass = m_dry + m_payload + max(0.0,m_prop)

    density,pressure = get_atmosphere(altitude)
    gx,gy = get_gravity(x,y)

    v = np.sqrt(vx**2 + vy**2)
    ux,uy = (vx/v,vy/v) if v>0 else (x/r,y/r)

    is_burning = m_prop > 0 and t < params['burn_time']

    if is_burning:

        thrust_mag = f_vac - (f_vac - f_sl) * (pressure / P_SL)
        mass_flow_rate = thrust_mag / (isp*G_0)
    else:
        thrust_mag = 0.0
        mass_flow_rate = 0.0

    radial_x, radial_y = x/r,y/r
    tangent_x, tangent_y = -radial_y,-radial_x

    if altitude < pitch_alt:
        tx, ty = radial_x, radial_y
    elif altitude < pitch_alt + 1500:
        # Phase 2: Pitch Kick (actively tilt the rocket towards horizontal)
        alpha = np.radians(pitch_angle_deg)
        tx = radial_x * np.cos(alpha) + tangent_x * np.sin(alpha)
        ty = radial_y * np.cos(alpha) + tangent_y * np.sin(alpha)
    else:
        if v< 0.1:
            tx, ty = radial_x, radial_y
        else:

            tx, ty = ux, uy

    ax_thrust = (thrust_mag*tx)/total_mass
    ay_thrust = (thrust_mag*ty)/total_mass

    drag_mag = 0.5 * cd * area * density * (v**2)
    ax_drag = (-drag_mag*ux)/total_mass
    ay_drag = (-drag_mag*uy)/total_mass

    ax = ax_thrust + ax_drag + gx
    ay = ay_thrust + ay_drag + gy

    dm_prop = -mass_flow_rate if is_burning else 0.0

    return [vx,vy,ax,ay,dm_prop]

def rk4_setup(t, Y, dt, params):

    Y = np.copy(Y)
    k1 = np.array(rocket_derivatives(t, Y, params))
    k2 = np.array(rocket_derivatives(t + dt/2, Y+k1*dt/2, params))
    k3 = np.array(rocket_derivatives(t + dt/2, Y+k2*dt/2, params))
    k4 = np.array(rocket_derivatives(t + dt, Y+k3*dt, params))

    return list(Y + (dt/6)*(k1+2*k2+2*k3+k4))

def run_simulation(params, dt=1.0, max_time=1200):

    x0 = 0.0
    y0 = R_E
    vx0 = 0.0
    vy0 = 0.0
    m_prop0 = params['m_prop']

    Y = [x0,y0,vx0,vy0,m_prop0]
    t = 0.0
    history = {'time': [], 'x': [], 'y': [], 'vx': [], 'vy': [], 'm_prop': [],
               'altitude': [], 'speed': [], 'g_force': [], 'dynamic_pressure': []}

    while t< max_time:

        r = np.sqrt(Y[0]**2 + Y[1]**2)
        alt = r-R_E

        if alt < -10.0 and t >5:
            break

        v = np.sqrt(Y[2]**2 + Y[3]**2)
        density, pressure = get_atmosphere(alt)
        q = 0.5 * density * (v**2)

        derivs = rocket_derivatives(t, Y, params)
        ax, ay = derivs[2] - get_gravity(Y[0], Y[1])[0], derivs[3]-get_gravity(Y[0], Y[1])[1]
        g_force = np.sqrt(ax**2 + ay**2) / G_0

        history['time'].append(t)
        history['x'].append(Y[0])
        history['y'].append(Y[1])
        history['vx'].append(Y[2])
        history['vy'].append(Y[3])
        history['m_prop'].append(Y[4])
        history['altitude'].append(alt)
        history['speed'].append(v)
        history['g_force'].append(g_force)
        history['dynamic_pressure'].append(q)

        Y = rk4_setup(t, Y, dt, params)
        t += dt

    return history