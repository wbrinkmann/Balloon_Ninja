"""Kalman filter for balloon falling prediction"""

# this code is adapted from https://github.com/comprobo25/recitation_examples/blob/main/kalman_filters

import numpy as np
import scipy as sp
import math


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
        dt (float): Timestep between camera frames

    Returns:
        F (np.ndarray): 9x9 state transition matrix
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
    Predicting where the balloon will be when it hits the plane that the Kinova arm is striking at.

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

    # Constants
    g = -9.82  # Gravity (m/s^2)
    v_terminal = (
        0.9144  # (m/s) - this is taken from approx. 3 ft/s from measurements taken
    )
    # TO DO: Explain drag and all in write-up
    # Quadratic drag parameter - assuming mass to be negligible right now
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


# In previous code versions had simulate_falling_balloon, but essentially used the same physics.
# For a while had a different script from which it was tested with just a video of a balloon falling.
# Ultimately, this was all deleted once we ahd the integrated files.
# Now this code is just here for the balloon_tracker_integrated to call upon functions.
