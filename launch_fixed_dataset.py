# launch.py

import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt
import time
import sys
import itertools
import csv
import os
from datetime import datetime
import h5py


class TrajectoryMuJoCoIntegration:
    def __init__(self, xml_file: str):
        # Load model & data
        self.model = mujoco.MjModel.from_xml_path(xml_file)
        self.data = mujoco.MjData(self.model)
        # IDs
        try:
            self.ball_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        except Exception:
            self.ball_joint_id = None
        self.ball_geom_name = "ping_pong_ball"
        self.table_geom_name = "table_surface"
        self.floor_geom_name = "court_floor"
        self.marker_geom_name = "marker"
        def safe_geom_id(name):
            try:
                return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            except Exception:
                return -1
        self.ball_geom_id = safe_geom_id(self.ball_geom_name)
        self.table_geom_id = safe_geom_id(self.table_geom_name)
        self.floor_geom_id = safe_geom_id(self.floor_geom_name)
        self.marker_id = safe_geom_id(self.marker_geom_name)
        if self.marker_id == -1:
            self.marker_id = None
        # Table constants
        self.table_height = 0.76
        self.table_half_x = 1.37
        self.table_half_y = 0.76
        self.g = 9.81
        
        self.phi =   0.2969
        self.theta = 0.3
        self.rpm_spin = [900,1000,1000]

        self.wheel_radius = 0.05
        self.first_table_hit = None   
        self.first_ground_hit = None  
        self.bounce_points = []       
        self.last_launch = None  

    def rpm_to_radsec(self, rpm):
        return rpm * 2.0 * np.pi / 60.
    
    def rpm_triplet_to_speed(self, rpm_triplet):   
        R = self.wheel_radius
        v_left = self.rpm_to_radsec(rpm_triplet[0]) * R
        v_right = self.rpm_to_radsec(rpm_triplet[1]) * R
        v_bottom = self.rpm_to_radsec(rpm_triplet[2]) * R
        speed = max(0.0, (abs(v_left) + abs(v_right) + abs(v_bottom)) / 3.0)
        return float(speed), (v_left, v_right, v_bottom)
    
    def spherical_to_velocity(self, phi, theta, speed):
        vx = speed * np.cos(theta) * np.cos(phi)
        vy = speed * np.cos(theta) * np.sin(phi)
        vz = speed * np.sin(theta)
        return np.array([vx, vy, vz], dtype=float)
    # -------------------------
    # Launch & spin application
    # -------------------------
    def calculate_initial_velocity_and_spin(self):
        speed, tangentials = self.rpm_triplet_to_speed(self.rpm_spin)
        v_linear = self.spherical_to_velocity(self.phi, self.theta, speed)
        w_tl = self.rpm_to_radsec(self.rpm_spin[0])
        w_tr = self.rpm_to_radsec(self.rpm_spin[1])
        w_bc = self.rpm_to_radsec(self.rpm_spin[2])
        side_coeff = 0.12
        top_coeff = 0.08
        yaw_coeff = 0.02
        wx = side_coeff * (w_tr - w_tl)    
        wy = top_coeff * (w_bc - 0.5 * (w_tl + w_tr))  
        wz = yaw_coeff * (0.5 * (w_tl + w_tr)) 
        w_vector = np.array([wx, wy, wz], dtype=float)
        print(f"[DEBUG] wheel_radius={self.wheel_radius}")
        print(f"[DEBUG] rpm_triplet={self.rpm_spin}")
        print(f"[DEBUG] speed_from_rpm={speed:.3f} m/s, v_linear={v_linear}")
        return v_linear, w_vector
        

    def launch_ball_in_mujoco(self, initial_pos, initial_vel, spin=None):
        mujoco.mj_resetData(self.model, self.data)
        self.data.time = 0.0
        self.first_table_hit = None
        self.first_ground_hit = None
        self.bounce_points = []
        self.last_launch = None
        if self.ball_joint_id is not None:
            qposadr = self.model.jnt_qposadr[self.ball_joint_id]
            qveladr = self.model.jnt_dofadr[self.ball_joint_id]
            self.data.qpos[qposadr:qposadr+3] = np.array(initial_pos, dtype=float)
            self.data.qpos[qposadr+3:qposadr+7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            self.data.qvel[qveladr:qveladr+3] = np.array(initial_vel, dtype=float)
            if spin is not None:
                self.data.qvel[qveladr+3:qveladr+6] = np.array(spin, dtype=float)
            else:
                self.data.qvel[qveladr+3:qveladr+6] = np.zeros(3, dtype=float)
        else:
            self.data.qpos[0:3] = np.array(initial_pos, dtype=float)
            self.data.qvel[0:3] = np.array(initial_vel, dtype=float)
            if spin is not None:
                self.data.qvel[3:6] = np.array(spin, dtype=float)

        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step1(self.model, self.data)
        self.last_launch = (np.array(initial_pos, dtype=float),
                            np.array(initial_vel, dtype=float),
                            np.array(spin, dtype=float) if spin is not None else None)
        print("\nBall launched:")
        print(f"  pos={initial_pos}, vel={initial_vel}")
        print(f"  spin={spin}")

    # -------------------------
    # Hitpoint marking
    # -------------------------
    def mark_hitpoint_in_viewer(self, pos):
        """Move the 'marker' geom to the hit position if marker exists."""
        if self.marker_id is not None:
            try:
                self.data.geom_xpos[self.marker_id] = np.array(pos, dtype=float)
                mujoco.mj_forward(self.model, self.data)
            except Exception:
                pass

    # -------------------------
    # Trajectory recording
    # -------------------------
    def record_full_trajectory(self, max_time=6.0):
     positions = []
     velocities = []
     times = []
    
     qposadr = self.model.jnt_qposadr[self.ball_joint_id] if self.ball_joint_id is not None else 0
     qveladr = self.model.jnt_dofadr[self.ball_joint_id] if self.ball_joint_id is not None else 0
     NET_POSITION = 1.37       
     TABLE_END = 2.75       
     TABLE_WIDTH = 0.76         
     GROUND_LEVEL = 0.0       
    
     trajectory_ended = False
     stop_reason = "unknown"
    
     while self.data.time < max_time and not trajectory_ended:
        # Step simulation
        mujoco.mj_step(self.model, self.data)
        
        pos = self.data.qpos[qposadr:qposadr+3].copy()
        vel = self.data.qvel[qveladr:qveladr+3].copy()
        
        # ALWAYS collect data for every position
        positions.append(pos)
        velocities.append(vel)
        times.append(self.data.time)
        
        # Check for table and ground collisions
        ncon = int(getattr(self.data, "ncon", 0))
        for i in range(ncon):
            try:
                c = self.data.contact[i]
            except IndexError:
                continue
                
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            ball_involved = (g1 == self.ball_geom_id) or (g2 == self.ball_geom_id)
            
            if not ball_involved:
                continue
                
            other = g2 if g1 == self.ball_geom_id else g1
            
            # Table hit detection
            if self.table_geom_id != -1 and other == self.table_geom_id and self.first_table_hit is None:
                pos_hit = c.pos.copy()
                vel_hit = vel.copy()
                spin_hit = self.data.qvel[qveladr+3:qveladr+6].copy()
                self.first_table_hit = (self.data.time, pos_hit, vel_hit, spin_hit)
                self.bounce_points.append(pos_hit)
                print(f"Table Hit: {pos_hit}")
                self.mark_hitpoint_in_viewer(pos_hit)
                positions.append(pos_hit)
                velocities.append(vel_hit)
                times.append(self.data.time)
                trajectory_ended=True
                stop_reason="table_hit_detected"
                break
            
            
            # Ground hit detection
            if self.floor_geom_id != -1 and other == self.floor_geom_id and self.first_ground_hit is None:
                pos_hit = c.pos.copy()
                vel_hit = vel.copy()
                spin_hit = self.data.qvel[qveladr+3:qveladr+6].copy()
                self.first_ground_hit = (self.data.time, pos_hit, vel_hit, spin_hit)
                self.bounce_points.append(pos_hit)
                print(f"Ground Hit: {pos_hit}")
                self.mark_hitpoint_in_viewer(pos_hit)
        
        # NEW STOPPING CONDITIONS FOR TABLE COVERAGE:
        
        # 1. Ball reached END OF TABLE (opponent's end)
        if pos[0] >= TABLE_END:
            trajectory_ended = True
            stop_reason = "table_end_reached"
            break
            
        # 2. Ball went BEYOND table width (left/right boundaries)
        if abs(pos[1]) > TABLE_WIDTH + 0.1:
            trajectory_ended = True
            stop_reason = "table_width_exceeded"
            break
            
        # 3. Ball hit GROUND after crossing net (complete trajectory)
        if pos[0] > NET_POSITION and pos[2] <= GROUND_LEVEL + 0.05:
            trajectory_ended = True
            stop_reason = "ground_hit_after_net"
            break
            
        # 4. Ball bounced and went BEYOND reasonable bounds
        if pos[0] > TABLE_END + 1.0:
            trajectory_ended = True
            stop_reason = "far_beyond_table"
            break
    
    # Time limit reached
     if self.data.time >= max_time:
        stop_reason = "time_limit_reached"
    
     print(f"Trajectory complete: {stop_reason}, Points: {len(positions)}, Time: {self.data.time:.3f}s")
     return np.array(positions), np.array(times), np.array(velocities)

    # -------------------------
    # Analysis + plotting
    # -------------------------
    def analyze_single_bounce_drill(self, positions):
        if positions.size == 0:
            print("No recorded positions.")
            return
        if self.last_launch:
            pos0, vel0, spin0 = self.last_launch
            print("\n" + "=" * 50)
            print(" LAUNCH INFO ")
            print("=" * 50)
            print(f"Launch Position: X={pos0[0]:.3f}, Y={pos0[1]:.3f}, Z={pos0[2]:.3f}")
            print(f"Launch Velocity: Vx={vel0[0]:.3f}, Vy={vel0[1]:.3f}, Vz={vel0[2]:.3f}")
            if spin0 is not None:
                print(f"Launch Spin (rad/s): {spin0}")
            print("=" * 50)
        if self.first_table_hit is not None:
            _, pos_t, vel_t, spin_t = self.first_table_hit
            print("\n" + "=" * 50)
            print(" TABLE HIT (first) ")
            print("=" * 50)
            print(f"Hit Position: X={pos_t[0]:.3f}, Y={pos_t[1]:.3f}, Z={pos_t[2]:.3f}")
            print(f"Velocity: Vx={vel_t[0]:.3f}, Vy={vel_t[1]:.3f}, Vz={vel_t[2]:.3f}")
            print(f"Spin (rad/s): Wx={spin_t[0]:.3f}, Wy={spin_t[1]:.3f}, Wz={spin_t[2]:.3f}")
            print("=" * 50)
        if self.first_ground_hit is not None:
            _, pos_g, vel_g, spin_g = self.first_ground_hit
            print("\n" + "=" * 50)
            print(" GROUND HIT (first) ")
            print("=" * 50)
            print(f"Hit Position: X={pos_g[0]:.3f}, Y={pos_g[1]:.3f}, Z={pos_g[2]:.3f}")
            print(f"Velocity: Vx={vel_g[0]:.3f}, Vy={vel_g[1]:.3f}, Vz={vel_g[2]:.3f}")
            print(f"Spin (rad/s): Wx={spin_g[0]:.3f}, Wy={spin_g[1]:.3f}, Wz={spin_g[2]:.3f}")
            print("=" * 50)

    def plot_trajectory(self, positions, times):
        if positions.size == 0:
            print("No data to plot.")
            return
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(positions[:, 0], positions[:, 2], '-b', linewidth=1.5)
        plt.axhline(self.table_height, color='k', linewidth=2, label='table top')
        plt.axvline(0.0, color='gray', linestyle='--', label='net')
        plt.xlabel('X (m)')
        plt.ylabel('Z (m)')
        plt.title('Side view (X-Z)')
        plt.grid(True)
        plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(positions[:, 0], positions[:, 1], '-r', linewidth=1.2)
        if self.bounce_points:
            pts = np.array(self.bounce_points)
            plt.scatter(pts[:, 0], pts[:, 1], color='green', marker='x', s=100, label='Hit points')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title('Top view (X-Y)')
        plt.grid(True)
        plt.axis('equal')
        plt.legend()
        plt.tight_layout()
        plt.show()

    # -------------------------
    # Drill / Passive modes
    # -------------------------
    def setup_robot_drill(self):
        x0, y0, z0 = -0.8,0.0,1.25
        target_x = 0.35
        target_y = 0.0
        target_z = self.table_height
        t_flight = 0.75
        return x0, y0, z0, target_x, target_y, target_z, t_flight

    def calculate_trajectory(self, x0, y0, z0, target_x, target_y, target_z, t_flight):
        speed, _ = self.rpm_triplet_to_speed(self.rpm_spin)
        v0 = self.spherical_to_velocity(self.phi, self.theta, speed)
        return v0

    def run_robot_drill(self, num_balls=3, ball_interval=2.0):
        print("Starting drill...")
        x0, y0, z0, target_x, target_y, target_z, t_flight = self.setup_robot_drill()
        _, spin_vector = self.calculate_initial_velocity_and_spin()
        spin_rad = spin_vector 
        for i in range(num_balls):
            print(f"\n--- Ball {i+1}/{num_balls} ---")
            tx = target_x 
            ty = target_y 

            v0 = self.calculate_trajectory(x0, y0, z0, tx, ty, target_z, t_flight)
            _, spin_vector = self.calculate_initial_velocity_and_spin()

            self.launch_ball_in_mujoco(np.array([x0, y0, z0], dtype=float), v0, spin=spin_vector)
            positions, times, velocities= self.record_full_trajectory()
            self.analyze_single_bounce_drill(positions)
            self.plot_trajectory(positions, times)

            if i < num_balls - 1:
                time.sleep(ball_interval)

    def run_passive_simulation(self):
    
     reset_cooldown = 2.0
     last_reset_time = 0.0
     wait_steps = 200
     step_count = 0
     launched = False

     print("Launching passive viewer...")
     viewer = mujoco.viewer.launch_passive(self.model, self.data)
     print("Passive mode started. Close the viewer to exit.")
     _, spin_vector = self.calculate_initial_velocity_and_spin()
     while viewer.is_running():
        mujoco.mj_step(self.model, self.data)
        time.sleep(self.model.opt.timestep * 4.0)
        if not launched and step_count >= wait_steps:
            x0, y0, z0, target_x, target_y, target_z, t_flight = self.setup_robot_drill()
            v0 = self.calculate_trajectory(x0, y0, z0, target_x, target_y, target_z, t_flight)
            _, spin_vector = self.calculate_initial_velocity_and_spin()
            self.launch_ball_in_mujoco(np.array([x0, y0, z0], dtype=float), v0, spin=spin_vector)
            launched = True
            last_reset_time = time.time()
            print("Ball launched!")
        ncon = int(getattr(self.data, "ncon", 0))
        for i in range(ncon):
            try:
                c = self.data.contact[i]
            except IndexError:
                continue 
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            ball_involved = (g1 == self.ball_geom_id) or (g2 == self.ball_geom_id)
            if not ball_involved:
                continue
            other = g2 if g1 == self.ball_geom_id else g1

            # Table hit
            if self.table_geom_id != -1 and other == self.table_geom_id and self.first_table_hit is None:
                pos_hit = self.data.qpos[self.model.jnt_qposadr[self.ball_joint_id]:self.model.jnt_qposadr[self.ball_joint_id]+3].copy()
                vel_hit = self.data.qvel[self.model.jnt_dofadr[self.ball_joint_id]:self.model.jnt_dofadr[self.ball_joint_id]+3].copy()
                spin_hit = self.data.qvel[self.model.jnt_dofadr[self.ball_joint_id]+3:self.model.jnt_dofadr[self.ball_joint_id]+6].copy()
                self.first_table_hit = (self.data.time, pos_hit, vel_hit, spin_hit)
                self.bounce_points.append(pos_hit)
                print(f"\nTable Hit: Position={pos_hit}, Velocity={vel_hit}, Spin={spin_hit}")
                self.mark_hitpoint_in_viewer(pos_hit)

            # Ground hit
            if self.floor_geom_id != -1 and other == self.floor_geom_id and self.first_ground_hit is None:
                pos_hit = self.data.qpos[self.model.jnt_qposadr[self.ball_joint_id]:self.model.jnt_qposadr[self.ball_joint_id]+3].copy()
                vel_hit = self.data.qvel[self.model.jnt_dofadr[self.ball_joint_id]:self.model.jnt_dofadr[self.ball_joint_id]+3].copy()
                spin_hit = self.data.qvel[self.model.jnt_dofadr[self.ball_joint_id]+3:self.model.jnt_dofadr[self.ball_joint_id]+6].copy()
                self.first_ground_hit = (self.data.time, pos_hit, vel_hit, spin_hit)
                self.bounce_points.append(pos_hit)
                print(f"\nGround Hit: Position={pos_hit}, Velocity={vel_hit}, Spin={spin_hit}")
                self.mark_hitpoint_in_viewer(pos_hit)
        qposadr = self.model.jnt_qposadr[self.ball_joint_id] if self.ball_joint_id is not None else 0
        pos = self.data.qpos[qposadr:qposadr+3]
        if (time.time() - last_reset_time > reset_cooldown and (pos[2] < 0.1 or abs(pos[0]) > 8.0)):
            print("Auto-resetting ball...")
            if self.last_launch:
                init_pos, init_vel, spin = self.last_launch
                self.launch_ball_in_mujoco(init_pos, init_vel, spin)
                last_reset_time = time.time()
        step_count += 1
        viewer.sync()

    def generate_parameter_combinations(self):
      phi_step = 0.01     
      theta_step = 0.01    
      rpm_step = 25     

      phi_range = 0.05    
      theta_range = 0.05   
      rpm_range = 100     
      phi_values = np.arange(self.phi - phi_range, self.phi + phi_range + phi_step, phi_step)
      theta_values = np.arange(self.theta - theta_range, self.theta + theta_range + theta_step, theta_step)
    
      rpm_left_values = np.arange(max(200, self.rpm_spin[0] - rpm_range), 
                               self.rpm_spin[0] + rpm_range + rpm_step, rpm_step)
      rpm_right_values = np.arange(max(200, self.rpm_spin[1] - rpm_range), 
                                self.rpm_spin[1] + rpm_range + rpm_step, rpm_step)
      rpm_bottom_values = np.arange(max(200, self.rpm_spin[2] - rpm_range), 
                                 self.rpm_spin[2] + rpm_range + rpm_step, rpm_step)

      combinations = list(itertools.product(phi_values, theta_values, 
                                        rpm_left_values, rpm_right_values, rpm_bottom_values))
    
      print(f"Generated {len(combinations)} parameter combinations")
      return combinations

    def run_comprehensive_table_coverage(self, use_viewer=True):
     print("=" * 70)
     print("COMPREHENSIVE TABLE COVERAGE - AUTO-INCREMENT DATASET GENERATION")
     print(f"Base: φ={self.phi:.4f}, θ={self.theta:.4f}, RPM={self.rpm_spin}")
     print("=" * 70)

     combinations = self.generate_parameter_combinations()
     all_trajectories = []
     x0, y0, z0 = -0.5, 0.0, 1.25
     launch_pos = np.array([x0, y0, z0], dtype=float)
     viewer = None

     if use_viewer:
        print(" Starting passive viewer...")
        viewer = mujoco.viewer.launch_passive(self.model, self.data)
     for i, (phi, theta, rpm_l, rpm_r, rpm_b) in enumerate(combinations):
        try:
            print(f"\n--- Trajectory {i+1}/{len(combinations)} ---")
            print(f"φ={phi:.4f}, θ={theta:.4f}, RPM=[{rpm_l}, {rpm_r}, {rpm_b}]")
            if viewer and not viewer.is_running():
                print("Viewer closed by user.")
                break
            self.phi = phi
            self.theta = theta
            self.rpm_spin = [rpm_l, rpm_r, rpm_b]
            v_linear, spin_vector = self.calculate_initial_velocity_and_spin()
            self.launch_ball_in_mujoco(launch_pos, v_linear, spin=spin_vector)
            positions, times, velocities = self.record_full_trajectory(max_time=6.0)
            if viewer:
                viewer.sync()
                time.sleep(0.3)  
            trajectory_data = {
           'trajectory_id': i + 1,
           'parameters': {'phi': phi, 'theta': theta, 'rpm_left': rpm_l, 'rpm_right': rpm_r, 'rpm_bottom': rpm_b},
           'physics': {'initial_velocity': v_linear, 'initial_spin': spin_vector},
           'trajectory': {'positions': positions, 'velocities': velocities, 'times': times, 'num_points': len(positions)},
           'events': {'table_hit': self.first_table_hit, 'ground_hit': self.first_ground_hit}
              } 

            all_trajectories.append(trajectory_data)
            if (i + 1) % 50 == 0:
                print(f"Progress: {i+1}/{len(combinations)} completed")
                
        except KeyboardInterrupt:
            print("Stopped by user")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue
    
    # Save dataset
     self.save_complete_dataset(all_trajectories)
    
     print(f" Complete! Generated {len(all_trajectories)} trajectories")
     return all_trajectories


    def save_complete_dataset(self, trajectories):
     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
     os.makedirs("table_coverage_dataset", exist_ok=True)
    
    # MAIN HDF5 FILE
     hdf5_file = f"table_coverage_dataset/trajectory_dataset_{timestamp}.h5"
     print(f"Creating HDF5 dataset: {hdf5_file}")
     with h5py.File(hdf5_file, 'w') as hf:
        
        # ROOT LEVEL ATTRIBUTES
        hf.attrs['dataset_creation_time'] = timestamp
        hf.attrs['total_trajectories'] = len(trajectories)
        hf.attrs['base_phi'] = self.phi
        hf.attrs['base_theta'] = self.theta
        hf.attrs['base_rpm_spin'] = self.rpm_spin
        hf.attrs['description'] = 'Table tennis ball trajectory dataset with launch parameters'
        
        # CREATE MAIN GROUP FOR ALL TRAJECTORIES
        trajectories_group = hf.create_group('trajectories')
        
        # FOR EACH TRAJECTORY, CREATE A SUBGROUP
        for i, traj in enumerate(trajectories):
            
            traj_id = traj['trajectory_id']
            traj_group = trajectories_group.create_group(f'trajectory_{traj_id:06d}')
            
            # LAUNCH PARAMETERS GROUP
            params_group = traj_group.create_group('launch_parameters')
            params = traj['parameters']
            launch_params_array = np.array([
                params['phi'],          
                params['theta'],       
                params['rpm_left'],    
                params['rpm_right'],    
                params['rpm_bottom']    
            ])
            
            params_group.create_dataset('launch_param', data=launch_params_array)
            
           
            # TRAJECTORY DATA GROUP
            trajectory_data_group = traj_group.create_group('trajectory_data')
            
            positions = traj['trajectory']['positions']
            velocities = traj['trajectory']['velocities']
            times = traj['trajectory']['times']
            
           
            trajectory_data_group.create_dataset('positions', data=positions, 
                                                compression='gzip', compression_opts=9)
            trajectory_data_group.create_dataset('velocities', data=velocities, 
                                                compression='gzip', compression_opts=9)
            trajectory_data_group.create_dataset('times', data=times, 
                                                compression='gzip', compression_opts=9)
            
            # METADATA FOR THIS TRAJECTORY
            trajectory_data_group.attrs['num_points'] = len(positions)
            trajectory_data_group.attrs['flight_time'] = times[-1] if len(times) > 0 else 0.0
            trajectory_data_group.attrs['max_x_reached'] = np.max(positions[:, 0]) if len(positions) > 0 else 0.0
            trajectory_data_group.attrs['final_position'] = positions[-1] if len(positions) > 0 else [0, 0, 0]
            
            # EVENTS GROUP
            events_group = traj_group.create_group('events')
            
            # Table hit data
            if traj['events']['table_hit']:
                table_hit_group = events_group.create_group('table_hit')
                hit_time, hit_pos, hit_vel, hit_spin = traj['events']['table_hit']
                table_hit_group.attrs['time'] = hit_time
                table_hit_group.create_dataset('position', data=hit_pos)
                table_hit_group.create_dataset('velocity', data=hit_vel) 
                table_hit_group.create_dataset('spin', data=hit_spin)
            else:
                events_group.attrs['table_hit'] = False
            
            # Ground hit data
            if traj['events']['ground_hit']:
                ground_hit_group = events_group.create_group('ground_hit')
                hit_time, hit_pos, hit_vel, hit_spin = traj['events']['ground_hit']
                ground_hit_group.attrs['time'] = hit_time
                ground_hit_group.create_dataset('position', data=hit_pos)
                ground_hit_group.create_dataset('velocity', data=hit_vel)
                ground_hit_group.create_dataset('spin', data=hit_spin)
            else:
                events_group.attrs['ground_hit'] = False
    
     print(f"\n HDF5 Dataset Created Successfully!")
     print(f"   Main HDF5 File: {hdf5_file}")
     print(f"   Total Trajectories: {len(trajectories)}")
    
    

    # -------------------------
    # Main
    # -------------------------
def main():
    xml_path = "radial_device.xml"
    
    try:
        sim = TrajectoryMuJoCoIntegration(xml_path)
        print("MuJoCo model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(1)
    
    print("Choose mode:")
    print("1 = Single drill + passive viewer (your original)")
    print("2 = HDF5 dataset generation (no viewer)")  
    print("3 = HDF5 dataset + passive viewer (see all shots!)")
    mode = input("Enter (1, 2, or 3): ")
    
    if mode == "3":
        trajectories = sim.run_comprehensive_table_coverage(use_viewer=True)
        
    elif mode == "2":
        trajectories = sim.run_comprehensive_table_coverage(use_viewer=False)
        
    else:
        num = int(input("Number of balls (default 1): ") or "1")
        interval = float(input("Interval between balls (default 2.0): ") or "2.0")
        sim.run_robot_drill(num_balls=num, ball_interval=interval)
        
        print("\n--- PASSIVE VIEWER MODE ---")
        sim.run_passive_simulation() 
    print("Simulation completed.")

if __name__ == "__main__":
     main()

