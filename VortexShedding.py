import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.stats import pearsonr
from tqdm import tqdm
from scipy.fft import rfft, rfftfreq
from scipy.signal import detrend, find_peaks
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap


N = 161                
domain_size = 5.0
iterations = 20000
reynolds = 100
radius = .2
N_l = 100               
kinematic_viscosity = 2 * radius / reynolds
truncation = 1000
Fs = 20
height_min = .2
density = 1.0
pressure_poisson_iterations = 50
U_in = 1.0  #There may be numerical stability issues if this is increased, 1.0 m/s = 2 knots of current
CFL = 0.5

def main():

    dt_list = []
    power_generated_list = []
    element_length = domain_size / (N - 1)
    x = np.linspace(0, domain_size, N)
    y = np.linspace(0, domain_size, N)
    X, Y = np.meshgrid(x, y)

    x_c = domain_size / 5.0
    y_c = domain_size / 2.0

    y_disp = 0.0 #Physical paramaters for simulating VIV oscillations 
    y_dot  = 0.0
    m  = 1    
    ma = 0.0     
    c_damp = 0.05
    k_stiff = 10.0


    circle = (X - x_c) ** 2 + (Y - y_c) ** 2 <= radius ** 2


    u_prev = np.zeros_like(X)
    u_prev[:, 0] = U_in
    v_prev = np.zeros_like(X)
    p_prev = np.zeros_like(X)


    c_sig = np.zeros(iterations)

    def central_difference_x(f):
        diff = np.zeros_like(f)
        diff[1:-1, 1:-1] = (f[1:-1, 2:] - f[1:-1, 0:-2]) / (2 * element_length)
        return diff

    def central_difference_y(f):
        diff = np.zeros_like(f)
        diff[1:-1, 1:-1] = (f[2:, 1:-1] - f[0:-2, 1:-1]) / (2 * element_length)
        return diff

    def laplace(f):
        diff = np.zeros_like(f)
        diff[1:-1, 1:-1] = (
            f[1:-1, 0:-2] + f[0:-2, 1:-1] - 4.0 * f[1:-1, 1:-1] +
            f[1:-1, 2:] + f[2:, 1:-1]
        ) / (element_length ** 2)
        return diff

    def compute_dt(u, v, dx, nu, CFL=0.3):   #CFL condition to improve stability
        umax = np.max(np.sqrt(u*u + v*v))
        umax = max(umax, 1e-8)
        dt_conv = CFL * dx / umax
        dt_visc = 0.25 * dx*dx / max(nu, 1e-12)
        return min(dt_conv, dt_visc)



    def lagrange_markers(radius, N_l, x_c, y_c):    #Lagrange markers on boundary of the sphere 
        theta = np.linspace(0.0, 2.0 * np.pi, N_l, endpoint=False)
        X_m = x_c + radius * np.cos(theta)
        Y_m = y_c + radius * np.sin(theta)
        ds = 2.0 * np.pi * radius / N_l
        return X_m, Y_m, ds


    def phi(r):    #4-point Peskin Kernel for VIV
        a = np.abs(r)
        out = np.zeros_like(a, dtype=float)
        m1 = a < 1.0
        m2 = (a >= 1.0) & (a < 2.0)
        out[m1] = 0.125 * (3 - 2 * a[m1] + np.sqrt(1 + 4 * a[m1] - 4 * a[m1] ** 2))
        out[m2] = 0.125 * (5 - 2 * a[m2] - np.sqrt(-7 + 12 * a[m2] - 4 * a[m2] ** 2))
        return out

    def idx4(pos, dx, Nn):      #Finding the closest grid points to Lagrangian markers on sphere boundary
        j0 = int(np.floor(pos / dx - 1.5))
        js = np.array([j0, j0 + 1, j0 + 2, j0 + 3], dtype=int)
        return np.clip(js, 0, Nn - 1)

    def interpolation_operator(u, v, X_m, Y_m, x, y, dx):   #Operator to calculate fluid velocities at Lagrangian points from nearby Eulerian points
        Ny, Nx = u.shape
        U_m = np.zeros_like(X_m, dtype=float)
        V_m = np.zeros_like(Y_m, dtype=float)
        for k, (xm, ym) in enumerate(zip(X_m, Y_m)):
            js = idx4(xm, dx, Nx)
            is_ = idx4(ym, dx, Ny)
            wx = phi((x[js] - xm) / dx)      
            wy = phi((y[is_] - ym) / dx)     
            W  = np.outer(wy, wx)            
            U_m[k] = (W * u[np.ix_(is_, js)]).sum()  
            V_m[k] = (W * v[np.ix_(is_, js)]).sum()
        return U_m, V_m


    def spread_operator(Fmx, Fmy, Xm, Ym, x, y, dx, ds):  #Operator to spread the forces on Lagrangian points to Eulerian grid
        Ny, Nx = len(y), len(x)
        Fx = np.zeros((Ny, Nx), dtype=float)
        Fy = np.zeros((Ny, Nx), dtype=float)
        inv_h2 = 1.0 / (dx * dx)
        for k, (xm, ym) in enumerate(zip(Xm, Ym)):
            js = idx4(xm, dx, Nx)
            is_ = idx4(ym, dx, Ny)
            wx = phi((x[js]  - xm) / dx)
            wy = phi((y[is_] - ym) / dx)
            W  = np.outer(wy, wx) * inv_h2
            Fx[np.ix_(is_, js)] += W * Fmx[k] * ds
            Fy[np.ix_(is_, js)] += W * Fmy[k] * ds
        return Fx, Fy

    fig_anim, ax_anim = plt.subplots(figsize=(7, 6))   #Animation code setup
    ax_anim.set_xlim(0, domain_size); ax_anim.set_ylim(0, domain_size)
    ax_anim.set_aspect("equal", adjustable="box")
    ax_anim.set_title("Von Kármán wake")

    bg = ax_anim.imshow(
        np.ones((N, N)) * 0.5,
        origin="lower",
        extent=[0, domain_size, 0, domain_size],
        cmap=ListedColormap(["#f0f0f0"]),
        vmin=0.0, vmax=1.0,
        interpolation="nearest",
        zorder=0,
    )
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad((0, 0, 0, 0))
    im_vort = ax_anim.imshow(
        np.full((N, N), np.nan),
        origin="lower",
        extent=[0, domain_size, 0, domain_size],
        cmap=cmap,
        interpolation="nearest",
        zorder=1,
    )
    cb_anim = fig_anim.colorbar(im_vort, ax=ax_anim, fraction=0.046, pad=0.04)
    cb_anim.set_label("vorticity")
    frames = []
    skip = 10

   
    for step in tqdm(range(iterations)):

        du_prev_dx = central_difference_x(u_prev)
        du_prev_dy = central_difference_y(u_prev)
        dv_prev_dx = central_difference_x(v_prev)
        dv_prev_dy = central_difference_y(v_prev)
        laplace_u_prev = laplace(u_prev)
        laplace_v_prev = laplace(v_prev)

   
        time_step_length = compute_dt(u_prev, v_prev, element_length, kinematic_viscosity )
        dt_list.append(time_step_length)
   #Step 1 of Chorin's Projection Method:
   #Solve the momentum equation first without pressure considerations 
        u = u_prev + time_step_length * (-(u_prev * du_prev_dx + v_prev * du_prev_dy) + kinematic_viscosity * laplace_u_prev)
        v = v_prev + time_step_length * (-(u_prev * dv_prev_dx + v_prev * dv_prev_dy) + kinematic_viscosity * laplace_v_prev)

    # initialize the lagrange points 
        y_center = np.clip(y_c + y_disp, radius, domain_size - radius)
        X_m, Y_m, ds = lagrange_markers(radius, N_l, x_c, y_center)

    # calculate the fluid's velocity at each lagrange point without pressure correction
        U_m, V_m = interpolation_operator(u, v, X_m, Y_m, x, y, element_length)

    
        U_bx = np.zeros_like(X_m)
        U_by = np.full_like(Y_m, y_dot)

     # Calculate forces exerted by fluid at each lagrange point using this immersed boundary method formula
        alpha = 1.0 / time_step_length
        alpha = min(alpha, 50.0)
        Fmx = density * alpha * (U_bx - U_m)
        Fmy = density * alpha * (U_by - V_m)


    # Apply spread operator to calculate force on Eulerian fluid
        F_x, F_y = spread_operator(Fmx, Fmy, X_m, Y_m, x, y, element_length, ds)

    # Update the fluid velocity of rest of the fluid with the force of the surface acting on the fluid (Newton's 3rd law)
        u += (time_step_length / density) * F_x
        v += (time_step_length / density) * F_y
   
    #Step 2 of Chorin's Projection's method
    # First round of boundary conditions before pressure correction step, 
        u[0, :]   = 0.0
        u[-1, :]  = 0.0
        u[:, 0]   = U_in
        u[:, -1]  = u[:, -2]
        v[0, :]   = 0.0
        v[-1, :]  = 0.0
        v[:, 0]   = 0.0
        v[:, -1]  = v[:, -2]

     
        du_dx = central_difference_x(u)
        dv_dy = central_difference_y(v)
        rhs = density / time_step_length * (du_dx + dv_dy)

    #Step 3 of Chorin's Projection Method:
    #Now apply pressure corrections using Jacobi's method
        p_next = p_prev.copy()
        for _ in range(pressure_poisson_iterations):
            p_old = p_next
            p_next = np.zeros_like(p_prev)
            p_next[1:-1, 1:-1] = 0.25 * (
                p_old[1:-1, 0:-2] + p_old[0:-2, 1:-1] +
                p_old[1:-1, 2:] + p_old[2:, 1:-1] -
                (element_length ** 2) * rhs[1:-1, 1:-1]
            )
    #Apply pressure boundary conditions
            p_next[0, :] = p_next[1, :]
            p_next[-1, :] = p_next[-2, :]
            p_next[:, 0] = p_next[:, 1]
            p_next[:, -1] = 0.0
            p_prev = p_next

    #Step 4 of Chorin's Projection Method:
    #Now incorporate the pressure corrections and compute the final fluid velocity 
        dp_next_dx = central_difference_x(p_next)
        dp_next_dy = central_difference_y(p_next)
        u_next = u - time_step_length / density * dp_next_dx
        v_next = v - time_step_length / density * dp_next_dy

    #Last round of boundary conditions for fluid velocity
        u_next[0, :]   = 0.0
        u_next[-1, :]  = 0.0
        u_next[:, 0]   = U_in
        u_next[:, -1]  = u_next[:, -2]
        v_next[0, :]   = 0.0
        v_next[-1, :]  = 0.0
        v_next[:, 0]   = 0.0
        v_next[:, -1]  = v_next[:, -2]

    #We use a simple time-stepping scheme to oscillate the sphere in the y direction
    #according to the calculated forces on the surface from direct-forcing immersed boundary method
        dA = element_length * element_length
        F_hx = -np.sum(F_x) * dA
        F_hy = -np.sum(F_y) * dA
        L_c = .1
        N_turns = 100
        a = .05
        y_cm = 1 + y_disp
        g = ((2*np.pi*N_turns*(a**2)) / L_c) * (1/(a**2 + (y_cm - L_c/2)**2)**1.5) - (1/(a**2 + (y_cm + L_c/2)**2)**1.5)
        u_m = .2
        R_load = 10
        c_m0 = (u_m**2 / (R_load*(2*radius)**4))
        F_m = - 1e-6 * c_m0*(g**2) * y_dot
        power_generated = - F_m * y_dot
        power_generated_list.append(power_generated)

    #Equations of motion for VIV oscillations
        y_ddot = (F_m + F_hy - c_damp * y_dot - k_stiff * y_disp) / (m + ma)
        y_dot  = y_dot  + time_step_length * y_ddot
        y_disp = y_disp + time_step_length * y_dot

    #Here we calculate correlational coefficients of each vortex being shed to calculate the
    # vortex shedding frequency  
        w_prev = (u_prev + v_prev).ravel()
        w_next = (u_next + v_next).ravel()
        V_prev = np.mean(np.sqrt(u_prev ** 2 + v_prev ** 2))
        V_curr = np.mean(np.sqrt(u_next ** 2 + v_next ** 2))
        A_fac = np.minimum(V_prev, V_curr) / max(V_prev, V_curr, 1e-12)
        corr, _ = pearsonr(w_prev, w_next)
        c_sig[step] = A_fac * corr

    #Calculate vorticity
        omega = central_difference_x(v_next) - central_difference_y(u_next)
        omax = np.nanmax(np.abs(omega)) + 1e-12
        im_vort.set_clim(vmin=-omax, vmax=omax)
        thr = np.nanpercentile(np.abs(omega), 85.0)
        omega_masked = omega.copy()
        omega_masked[np.abs(omega_masked) < thr] = np.nan
        if (step % skip) == 0:
            frames.append(omega_masked.T.copy())

      
        u_prev = u_next
        v_prev = v_next
        p_prev = p_next

   #Animation functions
    def init_anim():
        im_vort.set_data(np.full((N, N), np.nan))
        return (im_vort,)

    def update_anim(i):
        frame = frames[i]
        omax_i = np.nanmax(np.abs(frame)) + 1e-12
        im_vort.set_clim(vmin=-omax_i, vmax=omax_i)
        im_vort.set_data(frame)
        return (im_vort,)

    if len(frames) > 1:
        ani = FuncAnimation(
            fig_anim, update_anim, init_func=init_anim,
            frames=len(frames), interval=40, blit=True
        )

    plt.show()

    fig, ax = plt.subplots()
    cf = ax.contourf(X, Y, p_next, levels=60)
    fig.colorbar(cf, ax=ax)
    ax.streamplot(X, Y, u_next, v_next, color='black', density=1.2)
    ax.quiver(X, Y, u_next, v_next, pivot='mid', scale=None, alpha=0.3)
    ax.add_patch(Circle((x_c, y_c), radius, facecolor='black', edgecolor='black', alpha=1, zorder=5))
    ax.set_xlim(0, domain_size); ax.set_ylim(0, domain_size)
    ax.set_aspect('equal')
    ax.set_title("Pressure, streamlines, and velocity field")


    omega = central_difference_x(v_next) - central_difference_y(u_next)
    omega_masked = omega.copy()
    omega_masked[circle] = np.nan
    fig_w, ax_w = plt.subplots(figsize=(7, 6))
    cs = ax_w.contourf(X, Y, omega_masked, levels=60, cmap="viridis")
    cbar = fig_w.colorbar(cs, ax=ax_w)
    cbar.set_label("vorticity")
    ax.add_patch(Circle((x_c, y_c + y_disp), radius, color='k'))
    ax_w.add_patch(Circle((x_c, y_c), radius, color="k"))
    ax_w.set_aspect("equal", adjustable="box")
    ax_w.set_xlim(0, domain_size); ax_w.set_ylim(0, domain_size)
    ax_w.set_title("Vorticity field")
    plt.tight_layout()
    plt.show()

 
    t_full = np.cumsum(dt_list)
    if len(t_full) > truncation + 10:
        #Since we used adaptive time stepping to solve the Navier Stokes, 
        #we must resample to uniform time intervals to resample the signal and calculate the shedding frequency
        #using FFT
        t_seg = t_full[truncation:] - t_full[truncation]
        sig   = c_sig[truncation:].astype(float)
        sig  -= np.mean(sig)
        tu = np.arange(0.0, t_seg[-1], 1.0 / Fs)
        sigu = np.interp(tu, t_seg, sig)
        sigu = detrend(sigu, type='linear')
        w = np.hanning(sigu.size)
        Yf = rfft(w * sigu)
        Xf = rfftfreq(sigu.size, d=1.0 / Fs)
        peaks, properties = find_peaks(np.abs(Yf), height=height_min)
        shedding_frequency = Xf[peaks[0]]
        print(f"Shedding frequency: {shedding_frequency:0.4f} Hz")
        strouhal = shedding_frequency * 2 * radius
        print(f"Strouhal number: {strouhal:0.4f}")
        
       

            
        plt.figure()
        plt.plot(tu, sigu)
        plt.xlabel("Time (s)")
        plt.ylabel("Detrended corrected correlation coefficient")
        plt.title("Uniform and detrended resample for FFT")

      
        plt.figure()
        plt.plot(t_full, c_sig)
        plt.xlabel("Time (s)")
        plt.ylabel("Corrected correlation coefficient")
        plt.title("Raw correlation signal")

        fig_fft, ax_fft = plt.subplots()
        ax_fft.plot(Xf, np.abs(Yf), label="FFT amplitude")
        ax_fft.set_xlim(0, Fs / 2)
        ax_fft.plot([], [], ' ', label=f"Vortex shedding frequency = {shedding_frequency:.3e} Hz")
        ax_fft.plot([], [], ' ', label=f"Strouhal number = {strouhal:.3e}")
        ax_fft.set_xlabel("Frequency (Hz)")
        ax_fft.set_ylabel("Amplitude")
        ax_fft.set_title("FFT")
        ax_fft.legend()
        fig_fft.tight_layout()


        
        t_power = t_full[truncation:]
        P_power = np.array(power_generated_list[truncation:])
        avg_power = np.trapezoid(P_power,t_power) / (t_power[-1] - t_power[0])
        print(f"Average harvested power ≈ {avg_power:.6e} W")
        fig_p, ax_p = plt.subplots()
        ax_p.plot(t_full, power_generated_list, label="Instantaneous power")
        ax_p.plot([], [], ' ', label=f"Avg. power = {avg_power:.3e} W")
        ax_p.set_xlabel("Time (s)")
        ax_p.set_ylabel("Instantaneous power (W)")
        ax_p.set_title("Power extracted by EM damper")
        ax_p.legend()
        fig_p.tight_layout()

        






        plt.show()

if __name__ == "__main__":
    main()


