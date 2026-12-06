from planar_pusher import Pusher
import planar_pusher as pp
import numpy as np
import scipy.integrate as spi
import time
import os

# Generate trajectories for the planar pusher (patched for long-horizon Koopman training).
#
# Changes vs. the original:
#   1. control/sample time grid is np.arange(traj_len)*dt  (the old np.linspace(0, traj_len*dt, traj_len)
#      silently changed the sample time whenever traj_len changed: 0.125 s for 5 rows, 0.103 s for 31 rows)
#   2. the simulator's global debug lists are cleared every trajectory
#      (each trajectory appended ~700 entries x 3 lists -> tens of GB for 50k trajectories)
#   3. OPTIONAL (default OFF) control mix: iid uniform controls + held / saturated controls
#   4. OPTIONAL (default OFF) clipping of the controls so p1 in [0.07,0.11], p2 in [-2,2]
#   5. seed is a parameter that the caller changes per file (the old main reused the same seed for every file)

U_MAX = np.array([0.01, 0.5])          # same limits as the original: [-0.01,0.01] x [-0.5,0.5]


def sample_controls(rng, traj_len, mix=False):
    """Returns [traj_len, 2] controls.
    mode 0 (50%): iid uniform per step  (the original data)
    mode 1 (25%): piecewise-constant, each value held 3-8 steps
    mode 2 (25%): saturated (+-max) per channel, each value held 5-15 steps"""
    mode = rng.choice(3, p=[0.5, 0.25, 0.25]) if mix else 0
    if mode == 0:
        return rng.uniform(-U_MAX, U_MAX, size=(traj_len, 2))
    u = np.empty((traj_len, 2))
    for ch in range(2):
        t = 0
        while t < traj_len:
            hold = rng.integers(3, 9) if mode == 1 else rng.integers(5, 16)
            val = rng.uniform(-U_MAX[ch], U_MAX[ch]) if mode == 1 else rng.choice([-1.0, 1.0]) * U_MAX[ch]
            u[t:t + hold, ch] = val
            t += hold
    return u


P1_RANGE = (0.070, 0.110)    # keep the pusher radius near the original data range (deep penetration -> 30+ m/s blocks)
P2_RANGE = (-2.0, 2.0)       # the controller only needs p2 around 0; start range is +-pi/2


def limit_pusher_state(u, p1_0, p2_0, dt):
    """p1' = u1 and p2' = u2 exactly, so the pusher position is the running sum of u*dt.
    Clip each control so p1, p2 stay inside P1_RANGE / P2_RANGE."""
    u = u.copy()
    p1, p2 = p1_0, p2_0
    for k in range(len(u)):
        u[k, 0] = np.clip(u[k, 0], (P1_RANGE[0] - p1) / dt, (P1_RANGE[1] - p1) / dt)
        u[k, 1] = np.clip(u[k, 1], (P2_RANGE[0] - p2) / dt, (P2_RANGE[1] - p2) / dt)
        p1 += u[k, 0] * dt
        p2 += u[k, 1] * dt
    return np.clip(u, -U_MAX, U_MAX)


def generate_data(conduit_traj, max_energy, traj_len, pusher, save_path, num_states, dt, domains,
                  SAVE=False, VERBOSE=False, duration=1.0, seed=0, file_array_size=10000,
                  file_count=0, ctrl_mix=False, limit_pusher=False):
    """Generates trajectories [traj_len, 6 states + 2 controls]. Row k = (x_k, u_k); u_k acts on [t_k, t_k+dt)."""
    low_limit = [d[0] for d in domains]
    upper_limit = [d[1] for d in domains]

    data = []
    rng = np.random.default_rng(seed)
    print('Seed:', seed)
    start_time = time.time()
    prev_time = start_time
    num_subsamples = 1000
    i = 0

    ctrl_times = np.arange(traj_len) * dt             # <- fixed time grid (sample time == dt)

    min_pbody1 = 0.074
    max_pbody1 = 0.1

    while i <= file_array_size:
        i += 1
        IN_CONTACT = rng.choice([True, False])
        state0_delta = rng.uniform(low=low_limit, high=upper_limit, size=None)
        conduit_traj_ind = rng.choice(np.arange(0, conduit_traj.shape[0]))
        state0 = conduit_traj[conduit_traj_ind, :] + state0_delta
        ctrl_traj = sample_controls(rng, traj_len, ctrl_mix)

        if IN_CONTACT:
            state0[2] = rng.uniform(low=min_pbody1, high=pusher.block_diameter / 2, size=None)
        else:
            state0[2] = rng.uniform(low=pusher.block_diameter / 2, high=max_pbody1, size=None)
        if limit_pusher:
            ctrl_traj = limit_pusher_state(ctrl_traj, state0[2], state0[3], dt)

        def zoh_control(t):
            idx = np.searchsorted(ctrl_times, t, side='right') - 1
            idx = np.clip(idx, 0, len(ctrl_traj) - 1)
            return ctrl_traj[idx]

        def dynamics_zoh(t, state):
            return pusher.dynamics_bodyu(t, state, zoh_control(t))

        sol = spi.solve_ivp(dynamics_zoh, method='LSODA', t_span=(0, ctrl_times[-1]),
                            t_eval=ctrl_times, y0=state0)
        results = np.hstack([sol.y.T, ctrl_traj])      # [traj_len, state_dim + control_dim]
        if results.shape[0] != traj_len:
            print('integration failed for sample', i, '- skipped')
            continue
        data.append(results)

        # the simulator appends to these global lists on every RHS call -> memory leak
        pp.SURFACE_F_ARR.clear(); pp.BLOCK_F_ARR.clear(); pp.FC_ARR.clear()

        if i % num_subsamples == 0:
            print('Generating data for sample ' + str(i))
            print('Average time per sample: ' + str((time.time() - prev_time) / num_subsamples) + ' seconds')
            prev_time = time.time()

    print('Total elapsed time: ' + str(time.time() - start_time) + ' seconds')
    print('Number of sample trajectories: ' + str(len(data)))
    if SAVE:
        os.makedirs(save_path, exist_ok=True)
        fn = save_path + '/Fx_' + str(traj_len) + '_' + str(len(data)) + '_' + str(seed) + '_' + 'file' + str(file_count) + '.npy'
        np.save(fn, np.array(data))
        print('Data saved to ' + fn)
    return data
