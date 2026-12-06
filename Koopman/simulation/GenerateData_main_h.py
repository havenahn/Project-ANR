from planar_pusher import Pusher
import numpy as np
import argparse
import multiprocessing
from GenerateData_subset_h import generate_data

# Generate planar-pusher trajectories for the (long-horizon) Koopman model.
#   python GenerateData_main.py --seed 0 --num_files 1
# Run it twice with different --seed values (in two terminals) to get two independent files.

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate data for the planar pusher model.')
    parser.add_argument('--seed', type=int, default=0, help='Base seed. File j uses seed+j (the old code reused one seed -> identical files).')
    parser.add_argument('--num_files', type=int, default=1, help='Number of files to generate.')
    parser.add_argument('--num_samples', type=int, default=50000, help='Trajectories per file (+1, as in the original).')
    parser.add_argument('--traj_len', type=int, default=31, help='Rows per trajectory (31 -> 30 transitions).')
    parser.add_argument('--dt', type=float, default=0.125, help='Sample time. 0.125 s == the data the current models/ANR code use.')
    parser.add_argument('--ctrl_mix', action='store_true', help='Mix in held / saturated controls (default: off = iid uniform controls like the original data).')
    parser.add_argument('--limit_pusher', action='store_true', help='Clip controls so p1 in [0.07,0.11], p2 in [-2,2] (default: off).')
    args = parser.parse_args()

    traj_len = args.traj_len
    dt = args.dt
    save_path = 'data'
    num_states = 12
    max_energy = None

    block_diameter = 0.16
    block_mass = 0.827
    table_mu = 0.35
    pusher_mu = 0.3
    pusher_k = 1000

    x_domain = np.array([-block_diameter / 20, block_diameter / 20])
    y_domain = np.array([-block_diameter / 20, block_diameter / 20])
    pbody1_domain = np.array([-0.02, 0.02])
    pbody2_domain = np.array([-np.pi / 2, np.pi / 2])
    x_dot_domain = np.array([-0.3, 0.3])
    y_dot_domain = np.array([-0.3, 0.3])
    domains = [x_domain, y_domain, pbody1_domain, pbody2_domain, x_dot_domain, y_dot_domain]

    init_state = np.array([0, 0, block_diameter / 2, 0, 0, 0])
    pusher = Pusher(block_diameter, block_mass, table_mu, pusher_mu, pusher_k, init_state)
    conduit_traj = np.array([pusher.state])

    for loop_counter in range(args.num_files):
        print('File:', loop_counter)
        p1 = multiprocessing.Process(
            target=generate_data,
            args=(conduit_traj, max_energy, traj_len, pusher, save_path, num_states, dt, domains,
                  True, False, 1.0, args.seed + loop_counter, args.num_samples, loop_counter,
                  args.ctrl_mix, args.limit_pusher))
        p1.start()
        p1.join()
