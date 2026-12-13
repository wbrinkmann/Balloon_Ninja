"""This file"""

# this code is adapted from https://github.com/comprobo25/recitation_examples/blob/main/kalman_filters

import numpy as np
import scipy as sp
import math
import matplotlib.pyplot as plt

# Core functions


def predict(x, P, F, Q):
    """Returns a prediction update for state and covariance according to process model."""
    xt = F @ x
    Pt = F @ P @ F.T + Q
    return xt, Pt


# How does the code for this work with the @?
def update(x, P, z, H, R):
    """Performs an update to x, P given observation z according to measurement model H and measurement noise R."""
    S = H @ P @ H.T + R
    K = P @ H.T @ sp.linalg.inv(S)
    y = z - H @ x
    x = x + K @ y
    P = P - K @ H @ P
    return x, P


# This is where the code starts to vary from the starter code. For the balloon scenario we are operating in 3D.
# While we are abstracting to a 2D plane, we have to account for position, velocity, and acceleration. As a result
# we have the input x and y of the balloon from the machine vision portion of this project, and z will be kept constant
# as we will release the balloon from the same horizontal plane (y) distance.


def get_F_3d(dt):
    """
    Builds the 9x9 state transition matrix F for constant acceleration.
    Standard kinematics:
      p_new = p + v*dt + 0.5*a*dt^2
      v_new = v + a*dt
      a_new = a

    Args:
        dt (_type_): _description_

    Returns:
        F: _description_
    """
    F = np.eye(9)  # empty initial matrix
    for i in range(3):
        F[i, i + 3] = dt  # position += velocity * dt
        F[i, i + 6] = 0.5 * (dt**2)  # position += 0.5 * acceleration * dt^2
        F[i + 3, i + 6] = dt  # velocity += acceleration * dt
    return F


def get_Q_3d(dt, accel_var):
    """
    9x9 process noise matrix Q
    Returns a white noise model Q according to dt and accel_var

    dt: time step between camera frames in seconds
    accel_var: variance of acceleration that can't be modeled
    """
    # 1D kinematic white-noise block for [pos, vel, acc]
    q_1d = (
        np.array(
            [
                [0.25 * dt**4, 0.5 * dt**3, 0.5 * dt**2],
                [0.5 * dt**3, dt**2, dt],
                [0.5 * dt**2, dt, 1.0],
            ]
        )
        * accel_var
    )

    # 9x9 matrix across x, y, z
    Q = np.zeros((9, 9))
    for i in range(3):  # double check logic in this
        idx = [i, i + 3, i + 6]
        Q[np.ix_(idx, idx)] = q_1d
    return Q


# Unlike neato, here need the measurement matrix to be a 3 x 9 matrix for the x, y, z postions. The x9 is to allow matrix multiplication to work.
def get_H_3d():
    """
    3x9 measurement matrix
    Machine Vision gives 3D position [px, py, pz]
    """
    H = np.zeros((3, 9))
    H[0, 0] = 1.0  # Measure px
    H[1, 1] = 1.0  # Measure py
    H[2, 2] = 1.0  # Measure pz
    return H


def get_R_3d(sensor_var_xy, sensor_var_z):
    """
    3x3 measurement noise covariance matrix.
    Accounts for noise in depth which is not measured, but may occur.
    """
    return np.diag([sensor_var_xy, sensor_var_xy, sensor_var_z])


# Trying to predict the interception -
def predict_intercept(
    x_state, y_strike, current_time=0.0, max_horizon=3.0, step_dt=0.01
):
    """
    Predicting where the balloon will be when it hits the horizontal plane that the Kinova arm is striking at.

    Inputs:
        x_state (np.ndarray): Current state [px, py, pz, vx, vy, vz, ax, ay, az]
        y_strike (float): Target Y height (meters) in Kinova base_link frame
        max_horizon (float): Max seconds to look into future
        step_dt (float): Simulation time step
        drag_factor: air damping balloon descent

    Returns:
        intercept_xyz (np.ndarray or None): Predicted [x, y_strike, z] in meters
        time_to_hit (float or None): Seconds until balloon reaches y_strike
        future_path (np.ndarray): Nx3 array of predicted future points for plotting
    """
    px, py, pz, vx, vy, vz, ax_drag, ay_drag, az_drag = x_state
    future_path = []

    # This is kinda sketch and needs to be explained in write-up

    # cd = 0.47  # drag coefficient for a sphere
    # rho_air = 1.225  # Air density (kg/m^3)
    # radius_m = 0.14  # Balloon radius (m)
    # area = np.pi * radius_m**2
    # volume = (4.0 / 3.0) * np.pi * radius_m**3

    # m_added = 0.5 * rho_air * volume  # Approximate balloon mass
    # m_total = 0.004 + m_added  # Approximate balloon mass + added air mass (kg)

    # g = -9.81  # Gravity (m/s^2)

    # # Quadratic drag acceleration: a_drag = -(0.5 * rho * Cd * A / m_total) * |v| * v
    # drag_factor = (0.5 * rho_air * cd * area) / m_total  # 1/m

    # Constants
    g = -9.82  # Gravity (m/s^2)
    v_terminal = (
        0.9144  # (m/s) - this is taken from approx. 3 ft/s from measurements taken
    )

    # TO DO: Explain drag and all in write-up
    # Quadratic drag parameter - assuming mass to be negligble right now
    kappa = abs(g) / (v_terminal**2)

    # From initial videos taken we approximated the balloons falling at roughly 3 ft/s which is now being assumed the terminal velocity

    sim_t = 0.0
    while sim_t < max_horizon:
        # Quadratic drag uses both speed and velocity ()
        speed = math.sqrt(vx**2 + vy**2 + vz**2)
        ax_drag = -kappa * speed * vx  # horizontal air drag
        ay_drag = g - kappa * speed * vy  # gravity, vertical air drag and speed
        az_drag = -kappa * speed * vz  # depth air drag

        #  velocity changing based on acceleration and drag
        vx += ax_drag * step_dt
        vy += ay_drag * step_dt
        vz += az_drag * step_dt

        # iterate through the step position, not just with current velocity and acceleration (basic kinematic equations used before)
        px += vx * step_dt
        py += vy * step_dt
        pz += vz * step_dt
        # track time elapsed
        sim_t += step_dt

        future_path.append([px, py, pz])

        # Check if balloon has fallen down to or past the horizontal plane
        if py <= y_strike:
            # how much time until reaching target
            prev_py = future_path[-2][1] if len(future_path) >= 2 else x_state[1]
            dy = prev_py - py  # change in position
            frac = (prev_py - y_strike) / dy if dy > 1e-9 else 1.0  # double check this
            time_to_hit = (sim_t - step_dt) + frac * step_dt

            return (
                np.array([px, y_strike, pz], dtype=np.float64),
                time_to_hit,
                current_time + time_to_hit,
                np.array(future_path, dtype=np.float64),
            )

    return None, None, None, np.array(future_path, dtype=np.float64)

    # for t in np.arange(0.0, max_horizon, step_dt):
    #     # Projection using current velocity & acceleration
    #     # This math may be off because it is a balloon
    #     fx = px + vx * t + 0.5 * ax * (t**2)
    #     fy = py + vy * t + 0.5 * ay * (t**2)
    #     fz = pz + vz * t + 0.5 * az * (t**2)
    #     future_path.append([fx, fy, fz])

    #     # Check if balloon has fallen down to or past the horizontal plane
    #     if fy <= y_strike and t > 0:
    #         return np.array([fx, y_strike, fz]), t, np.array(future_path)

    # return None, None, np.array(future_path)


# This is the neato code
# def simulate_realworld_neato(sensor_var, process_var, vel=1.0, step=1, dt=1.):
#     """Simulates the movement of a Neato and measurement in the world.
#     Input:
#         sensor_var
#         process_var
#         vel (float): velocity of the bot
#         step (int): number of simulation snapshots
#         dt (float): time delta between simulation snapshots
#     Return:
#         xs (array(float)): real positions
#         zs (array(float)): observed positions
#     """
#     x = 0.  # initial position
#     sensor_std = math.sqrt(sensor_var)  # compute sensor standard deviation from variance
#     process_std = math.sqrt (process_var)  # compute process standard deviation from variance
#     xs, zs = [] ,[]
#     for i in range(step):
#         v = vel + (np.random.randn() * process_std)
#         x += v * dt  # simple velocity based update
#         xs.append(x)
#         zs.append(x + np.random.randn() * sensor_std)  # noise corrupted observation
#     return np.array(xs), np.array(zs)

# xs, zs = simulate_realworld_neato(0.2, 0.1, vel=1., step=10, dt=0.5)
# plt.plot(xs, marker=".", ms=10, label="Real Path")
# plt.plot(zs, linestyle="--", marker="*", ms=10, label="Observations")
# plt.legend()
# plt.show()


# Instead of simulate_neato, here have simulate_balloon falling - I think this is okay
def simulate_falling_balloon(
    sensor_std_xy=0.015, sensor_std_z=0.03, dt=1 / 30.0, steps=45
):
    """
    Simulate balloon dropping from above the robot.

    Input:
        sensor_std_xy
        sensor_std_z
        dt
        steps (float)
        velocity
        position


    Return:
        true_xyz (array(float)): real positions
        obs_xys (array(float)): observed positions


    """
    # Base of arm is position 0, 0, 0

    pos = np.array(
        [0.10, 1.30, 1.50]
    )  # Start 0.45m in front of arm, 1.3m high, depth approximated (currently matches the simulator for video)
    vel = np.array([0.05, 0.03, 0.00])  # Slight initial horizontal drift
    g = -9.81  # gravity (m/s^2)

    terminal_vel = 0.9144  # m/s (this is 3ft/s)

    drag_coeff = (
        abs(g) / terminal_vel
    )  # this assumes constant speed in a fluid - also need to address in write-up

    substeps = 30
    sub_dt = dt / substeps

    true_xyz, obs_xyz = [], []
    for _ in range(steps):
        for _ in range(
            substeps
        ):  # physics for another sub-step, this could help assuming 30 fps

            acc = np.array(
                [
                    -drag_coeff * vel[0],
                    g - drag_coeff * vel[1],
                    -drag_coeff * vel[2],
                ]
            )
            vel = vel + acc * sub_dt
            pos = pos + vel * sub_dt
        # camera noise
        noise = np.array(
            [
                np.random.normal(0.0, sensor_std_xy),
                np.random.normal(0.0, sensor_std_xy),
                np.random.normal(0.0, sensor_std_z),
            ]
        )
        true_xyz.append(pos.copy())
        obs_xyz.append(pos + noise)

    return np.array(true_xyz), np.array(obs_xyz)

    # true_xyz, obs_xyz = [], []
    # for _ in range(steps):
    #     # Acceleration, velocity, and position including air drag
    #     acc = np.array(
    #         [-drag_coeff * vel[0], -drag_coeff * vel[1], g - drag_coeff * vel[2]]
    #     )
    #     vel = vel + acc * dt
    #     pos = pos + vel * dt

    #     # Noise (in meters)
    #     noise = np.array(
    #         [
    #             np.random.randn() * sensor_std_xy,
    #             np.random.randn() * sensor_std_xy,
    #             np.random.randn() * sensor_std_z,
    #         ]
    #     )
    #     true_xyz.append(pos.copy())
    #     obs_xyz.append(pos + noise)

    # return np.array(true_xyz), np.array(obs_xyz)


# The changed main recursive loop

if __name__ == "__main__":
    dt = 1.0 / 30.0  # Basing this off of a camera frame rate - what is our actual??
    y_strike = 0.25  # Height (m) where arm should intercept the balloon

    # Simulated 3D camera detections
    true_poses, observations = simulate_falling_balloon(dt=dt, steps=45)

    # Ground-truth frame and time for comparison
    hit_frames = np.where(true_poses[:, 1] <= y_strike)[0]  # AI
    true_hit_time = hit_frames[0] * dt if len(hit_frames) > 0 else None  # AI

    # Initialize 9D state using the first detection (this needs to be updated from Matthew's code!!!)
    z0 = observations[0]
    x = np.array(
        [
            z0[0],
            z0[1],
            z0[2],  # Initial [px, py, pz] from first frame
            0.0,
            -0.7, #Close to the termianl velocity
            0.0,  # Initial [vx, vy, vz] guess
            0.0,
            0.0,  # Initial acceleration, now at 0 once ti reaches the terminal velocity
            0.0,
        ]
    )

    # 9x9 initial state covariance P (low uncertainty on initial pos, higher on vel/acc) - need to justify this
    P = np.diag(
        [
            0.05,
            0.05,
            0.05,  # Position variance (m^2)
            1.0,
            1.0,
            1.0,  # Velocity variance ((m/s)^2)
            5.0,
            5.0,
            5.0,  # Acceleration variance ((m/s^2)^2)
        ]
    )

    # System matrices - values may need to be changed to reflect real-world
    F = get_F_3d(dt)
    Q = get_Q_3d(dt, accel_var=2.0)
    H = get_H_3d()
    R = get_R_3d(
        sensor_var_xy=0.015**2, sensor_var_z=0.03**2
    )  # Camera measurement noise

    x_filter = []
    intercept_guesses = []

    for step_idx, z in enumerate(observations):
        now = step_idx * dt
        x_predict, P_predict = predict(x, P, F, Q)
        x, P = update(x_predict, P_predict, z, H, R)

        hit_pt, t_rem, t_abs, _ = predict_intercept(
            x, y_strike=y_strike, current_time=now
        )
        if hit_pt is not None and step_idx % 5 == 0:
            print(
                f"t={now:4.2f}s | Hit in {t_rem:4.2f}s (at t={t_abs:4.2f}s, "
                f"true={true_hit_time:4.2f}s) | X={hit_pt[0]:.3f}m"
            )
    # Previous
    # # Iterate through observations
    # for step_idx, z in enumerate(observations):
    #     now = step_idx * dt
    #     # This is for the simulated, will need to change for live ROS2
    #     x_predict, P_predict = predict(x, P, F, Q)
    #     x, P = update(x_predict, P_predict, z, H, R)
    #     x_filter.append(x.copy())

    #     # Predicting where the balloon will cross horizontal plane
    #     hit_pt, t_hit, future_path = predict_intercept(x, y_strike=y_strike)

    #     if hit_pt is not None:
    #         intercept_guesses.append((step_idx, hit_pt, t_hit))

    # xf = np.array(x_filter)

    # # Visualizing
    # plt.figure(figsize=(10, 5))
    # plt.plot(true_poses[:, 2], "k-", lw=2, label="True Balloon Z (m)")
    # plt.plot(observations[:, 2], "r*", ms=6, alpha=0.6, label="Noisy Y (m)")
    # plt.plot(xf[:, 2], "b-", lw=2, label="Kalman Filtered Y (m)")
    # plt.axhline(
    #     y_strike,
    #     color="green",
    #     linestyle="--",
    #     label=f"Arm Strike Plane (y={y_strike}m)",
    # )
    # plt.xlabel("Camera Frame (30 Hz)")
    # plt.ylabel("Height Y (meters)")
    # plt.title("3D Kalman Filter: Falling Balloon Height & Intercept Plane")
    # plt.legend()
    # plt.grid(True)
    # plt.show()
